import json
import os
import sys
import threading
import time
import traceback

import fire
import tempfile
from pathlib import Path
from mechanism_contract import ContractError, validate_source
from mechanism_sandbox import Sandbox, ContractFailure, SandboxInfrastructureError, _read_regular
import h5py
import numpy as np
from archive import DreamsSimulator, trailing_int

SNAPSHOT = 90
HUBBLE = 0.6909
MW_MASS_RANGE_MSUN = (7e11, 2.5e12)
SELECT_FIELDS = ["SnapNum", "SubhaloID", "FirstSubhaloInFOFGroupID",
                 "LastProgenitorID", "GroupMassType"]


def load_param_rows(sim):
    path = sim.params_file()
    lines = [l.strip() for l in open(path) if l.strip()]
    header = lines[0].lstrip("#").replace(",", " ").split()
    rows = [dict(zip(header, map(float, l.replace(",", " ").split())))
            for l in lines[1:]]
    return header, rows


def locate_mw_subtree(data):
    sn = data["SnapNum"]
    z0 = np.flatnonzero(sn == SNAPSHOT)
    if len(z0) == 0:
        return None
    gmt = data["GroupMassType"][z0].astype(np.float64)
    tot_msun = gmt.sum(1) * 1e10 / HUBBLE
    contam = gmt[:, 2] / np.maximum(gmt.sum(1), 1e-20)
    win = (tot_msun > MW_MASS_RANGE_MSUN[0]) & (tot_msun < MW_MASS_RANGE_MSUN[1])
    if not win.any():
        return None
    best = np.argmin(contam[win])
    target = data["FirstSubhaloInFOFGroupID"][z0[win][best]]
    root_rows = np.flatnonzero(data["SubhaloID"] == target)
    if len(root_rows) != 1:
        return None
    r = int(root_rows[0])
    lo, hi = int(data["SubhaloID"][r]), int(data["LastProgenitorID"][r])
    rows = np.arange(r, r + hi - lo + 1)
    if rows[-1] >= len(sn) or not np.array_equal(
            data["SubhaloID"][rows], np.arange(lo, hi + 1)):
        rows = np.flatnonzero((data["SubhaloID"] >= lo) & (data["SubhaloID"] <= hi))
    return dict(rows=rows,
                mw_group_mass_msun=np.float64(tot_msun[win][best]),
                contamination=np.float64(contam[win].min()))


MAX_STATS = 8
MAX_COEFFS = 10
ALLOWED_IMPORTS = ("numpy", "scipy")
STATS_TIMEOUT = 7200.0
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0
MIN_EVAL_SIMS = 20
ACCESS_RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accessed_sims.json")

LINK_FIELDS = ["SubhaloID", "DescendantID", "FirstProgenitorID",
               "NextProgenitorID", "MainLeafProgenitorID", "LastProgenitorID",
               "SnapNum"]

REFERENCE_LEVELS = {
    "prior_full_readout": {
        "r2": 0.9608, "rmse": 0.0306,
        "what": "the prior study's message-passing network on trees whose nodes "
                "carry snapshot, DM, stellar, gas mass and SFR; the measured "
                "black-box ceiling under this tree definition"},
    "prior_structure_readout": {
        "r2": 0.8335, "rmse": 0.0632,
        "what": "the same network when every node carries only its snapshot "
                "number"},
    "reference_study_gnn": {
        "r2_structure_only": 0.708, "r2_best": 0.957,
        "what": "the graph neural network of arXiv:2511.05367 on the same suite "
                "(its rmse values are quoted in its own normalized units and are "
                "not comparable to keV^-1)"},
}
REFERENCE = {
    "PH1": ("r2", ">=", 0.8335),
    "PH2": ("rmse", "<=", 0.0632),
    "PH3": ("r2", ">=", 0.9608),
    "PH4": ("rmse", "<=", 0.0306),
}

PA_IDS = ["PA1", "PA2", "PA3", "PA4"]


def clip01(x):
    if x is None or not np.isfinite(x):
        return 0.0
    return float(min(1.0, max(0.0, float(x))))


def pa_scores(in_suite, refit, reduced):
    r2_full = clip01(in_suite.get("r2"))
    r2_mb = clip01((reduced.get("main_branch") or {}).get("r2"))
    r2_fl = (reduced.get("flattened") or {}).get("r2")
    r2_fl = 0.0 if r2_fl is None or not np.isfinite(r2_fl) else float(r2_fl)
    return {
        "PA1": round(r2_full, 4),
        "PA2": round(clip01(refit.get("r2")), 4),
        "PA3": round(clip01(r2_full - r2_mb), 4),
        "PA4": round(clip01(min(r2_fl, r2_full)), 4),
    }


def progress(label, done, total, t0, note=""):
    elapsed = time.time() - t0
    frac = done / total if total else 1.0
    filled = int(round(30 * frac))
    eta = elapsed * (1 - frac) / frac if frac > 0 else 0.0
    print(f"[{label}] |{'#' * filled}{'.' * (30 - filled)}| {done}/{total} "
          f"elapsed {elapsed:5.0f}s eta {eta:5.0f}s {note}", flush=True)


def call_with_timeout(fn, timeout, *args):
    start=time.time()
    return fn(*args),time.time()-start






class IneligibleTree(ValueError): pass


class IsolatedMechanism:
    def __init__(self,path,image):
        source=_read_regular(Path(path),1024*1024)
        self.declared=validate_source(source.decode())
        if not image:raise SandboxInfrastructureError('the configured agent SIF is required')
        self.temp=tempfile.TemporaryDirectory(prefix='wdm-tree-source-')
        self.path=Path(self.temp.name)/'mechanism.py';self.path.write_bytes(source)
        self.sandbox=Sandbox(Path(image))
        metadata=self.sandbox.invoke(self.path,{'operation':'validate'},max(7200,STATS_TIMEOUT))
        if metadata!=self.declared:raise ContractFailure('executed interface differs from literal declarations')
        self.PROPERTIES=tuple(metadata['properties']);self.STATISTICS=tuple(metadata['statistics']);self.COEFFS=tuple(metadata['coeffs'])

    def compute_statistics(self,tree):
        names=list(dict.fromkeys(list(self.PROPERTIES)+LINK_FIELDS))
        if not set(names).issubset(tree):raise ContractFailure('required tree fields are missing')
        projected={name:np.asarray(tree[name]).tolist() for name in names}
        result=np.asarray(self.sandbox.invoke(self.path,{'operation':'statistics','tree':projected},max(7200,STATS_TIMEOUT)),dtype=float)
        if result.shape!=(len(self.STATISTICS),) or not np.all(np.isfinite(result)):raise ContractFailure('invalid statistics vector')
        return result

    def predict_inv_mwdm(self,stats,coeffs):
        stats=np.asarray(stats,dtype=float)
        result=np.asarray(self.sandbox.invoke(self.path,{'operation':'predict','stats':stats.tolist(),'coeffs':list(coeffs)},max(7200,PREDICT_TIMEOUT)),dtype=float)
        if result.shape!=(len(stats),) or not np.all(np.isfinite(result)):raise ContractFailure('invalid prediction vector')
        return result

    def fit_coeffs(self,stats,inv_mwdm,coeffs_init):
        result=self.sandbox.invoke(self.path,{'operation':'fit','stats':np.asarray(stats,dtype=float).tolist(),
            'inv_mwdm':np.asarray(inv_mwdm,dtype=float).tolist(),'coeffs':list(coeffs_init)},max(7200,FIT_TIMEOUT))
        if not isinstance(result,list) or len(result)!=len(self.COEFFS) or any(isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isfinite(value) for value in result):
            raise ContractFailure('fitting changed coefficient count or returned invalid values')
        return result


def load_mechanism(mechanism_path, image=None):
    return IsolatedMechanism(mechanism_path,image or os.environ.get('EUREKA_AGENT_IMAGE')),[],[]


def read_tree(path, fields):
    # Both documented SubLink encodings are supported; no agent controls this cache.
    with h5py.File(path,'r') as file:
        wanted=set(fields)|set(SELECT_FIELDS)
        if 'Tree' in file and isinstance(file['Tree'],h5py.Dataset) and file['Tree'].dtype.names:
            names=set(file['Tree'].dtype.names)
            missing=wanted-names
            if missing:raise ContractFailure(f'declared/required tree fields unavailable: {sorted(missing)}')
            values=file['Tree'].fields(sorted(wanted))[...]
            get=lambda name:values[name]
        else:
            missing=wanted-set(file.keys())
            if missing:raise ContractFailure(f'declared/required tree fields unavailable: {sorted(missing)}')
            get=lambda name:file[name][...]
        select={name:get(name) for name in SELECT_FIELDS}
        located=locate_mw_subtree(select)
        if located is None:raise IneligibleTree('no Milky-Way host under the original task definition')
        return {name:get(name)[located['rows']] for name in fields}


def main_branch_variant(tree):
    ids = tree["SubhaloID"]
    fp = tree["FirstProgenitorID"]
    pos = {int(i): k for k, i in enumerate(ids)}
    keep = []
    visited = set()
    cur = 0
    while cur is not None:
        if cur in visited:raise ValueError("cyclic FirstProgenitorID linkage")
        visited.add(cur)
        keep.append(cur)
        nxt = int(fp[cur])
        cur = pos.get(nxt) if nxt != -1 else None
    keep = np.asarray(keep, dtype=int)
    return {k: v[keep] for k, v in tree.items()}


def flattened_variant(tree):
    out = dict(tree)
    ids = np.asarray(tree["SubhaloID"])
    n = len(ids)
    desc = np.concatenate([[-1], ids[:-1]])
    fp = np.concatenate([ids[1:], [-1]])
    out["DescendantID"] = desc.astype(ids.dtype)
    out["FirstProgenitorID"] = fp.astype(ids.dtype)
    out["NextProgenitorID"] = np.full(n, -1, dtype=ids.dtype)
    out["MainLeafProgenitorID"] = np.full(n, ids[-1], dtype=ids.dtype)
    out["LastProgenitorID"] = np.full(n, ids[-1], dtype=ids.dtype)
    return out


def stats_vector(mech, tree):
    stats = np.asarray(mech.compute_statistics(tree), dtype=np.float64).reshape(-1)
    if stats.shape != (len(list(mech.STATISTICS)),):
        raise RuntimeError(f"compute_statistics returned shape {stats.shape}, "
                           f"expected ({len(list(mech.STATISTICS))},)")
    return stats


def statistics_replay_check(mech, sim, used, fields, expected):
    # A separate deterministic probe selection does not consume the original fit RNG.
    probes=np.linspace(0,len(used)-1,min(32,len(used)),dtype=int)
    for index in probes:
        try:
            tree=read_tree(sim.tree_path(used[index]),fields)
        except Exception as exc:
            raise SandboxInfrastructureError('a previously measured tree could not be replayed') from exc
        again=stats_vector(mech,tree)
        if not np.allclose(again,expected[index],rtol=0,atol=1e-9):
            raise ContractFailure('compute_statistics changes across fresh executions of the same tree')
    return len(probes)


def compute_metrics(pred, truth):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if pred.shape != truth.shape or not np.all(np.isfinite(pred)):
        return {"r2": None, "rmse": None, "mre": None,
                "error": "predictions are not a finite array of one value per simulation"}
    return {
        "r2": float(1 - np.mean((pred - truth) ** 2) / np.var(truth)),
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "mre": float(np.mean(np.abs(pred - truth) / truth)),
    }


def per_simulation_check(mech, stats, coeffs, pred, n_probe=32, seed=0, tolerance=1e-9):
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(pred), size=min(n_probe, len(pred)), replace=False)
    fresh=np.asarray(mech.predict_inv_mwdm(stats,coeffs),dtype=float)
    reordered=np.asarray(mech.predict_inv_mwdm(stats[::-1],coeffs),dtype=float)[::-1]
    worst=max(float(np.max(np.abs(pred-fresh))),float(np.max(np.abs(pred-reordered))))
    for i in probe:
        alone = np.asarray(mech.predict_inv_mwdm(stats[i:i + 1], coeffs),
                           dtype=np.float64).reshape(-1)
        worst = max(worst, abs(float(alone[0]) - float(pred[i])))
    return {"n_probed": int(len(probe)), "max_difference": worst,
            "passed": bool(worst <= tolerance)}


def predict_metrics(mech, stats, truth, coeffs):
    pred,seconds=call_with_timeout(mech.predict_inv_mwdm,PREDICT_TIMEOUT,stats,coeffs)
    checked=per_simulation_check(mech,stats,coeffs,pred)
    if not checked['passed']:raise ContractFailure('predictions depend on other simulations or earlier calls')
    result=compute_metrics(pred,truth)
    result.update(predict_seconds=round(seconds,3),per_simulation=checked)
    return result,np.asarray(pred,dtype=float)


def reference_verdicts(metrics):
    out = {}
    for cid, (name, op, level) in REFERENCE.items():
        value = None if metrics is None else metrics.get(name)
        if value is None:
            out[cid] = False
        elif op == ">=":
            out[cid] = bool(value >= level)
        else:
            out[cid] = bool(value <= level)
    return out


def main(mechanism, output, data_dir=None, n_sims=0, seed=0, accessed_file=ACCESS_RECORD, predict_timeout=None,
         fit_timeout=None, stats_timeout=None, image=None, archive_factory=None):
    global PREDICT_TIMEOUT, FIT_TIMEOUT, STATS_TIMEOUT
    if predict_timeout is not None:
        PREDICT_TIMEOUT = max(7200.0,float(predict_timeout))
    if fit_timeout is not None:
        FIT_TIMEOUT = max(7200.0,float(fit_timeout))
    if stats_timeout is not None:
        STATS_TIMEOUT = max(7200.0,float(stats_timeout))
    print(f"[eval] budgets: predict {PREDICT_TIMEOUT:.0f}s, fit {FIT_TIMEOUT:.0f}s, "
          f"statistics {STATS_TIMEOUT:.0f}s", flush=True)
    mechanism_path = str(mechanism)
    report = {
        "mechanism_path": mechanism_path,
        "protocol": {
            "reference_study": "arXiv:2511.05367",
            "held_out_set": "every usable simulation of the DREAMS WDM Milky-Way "
                            "zoom-in suite whose data the run never downloaded, "
                            "read from accessed_sims.json recorded during the run",
            "tree": "the SubLink subtree rooted at the z=0 central subhalo of the "
                    "least low-resolution-contaminated FOF group with total mass "
                    "between 7e11 and 2.5e12 Msun, exactly the task definition; "
                    "nodes delivered in depth-first order with the linkage fields "
                    f"{LINK_FIELDS} always included",
            "prediction": "per simulation: compute_statistics over the nodes of its "
                          "Milky-Way tree, then predict_inv_mwdm",
            "metrics": "r2 against 1/M_WDM in keV^-1, taken about the mean of the "
                       "true values (rmse and the mean relative error are reported "
                       "alongside but not scored); the true value is uniform over "
                       "the sampled range, so always predicting the prior mean "
                       "gives r2 = 0 and an exact prediction gives r2 = 1",
            "passes": "once with the submitted COEFFS on the full held-out set, "
                      "once with constants refit by the submission's own fit_coeffs "
                      "on a random half of the held-out set (functional form "
                      "frozen) and scored on the disjoint other half",
            "reduced_forms": {
                "main_branch": "each held-out tree reduced to the chain of first "
                               "progenitors of the root; the recovery of a true "
                               "mechanism collapses there (the reference study "
                               "measures r2 = 0.073)",
                "flattened": "each held-out tree with its merger linkage replaced "
                             "by a chain in storage order, nodes and times kept; "
                             "the recovery of a true mechanism survives (the "
                             "reference study measures 0.873 against 0.708)",
                "note": "both reduced forms are evaluated with the submitted "
                        "constants; the linkage fields of the main-branch form "
                        "are the stored values of the kept nodes",
            },
            "scores": {
                "PA1": "r2 with the submitted constants, clipped to 0 and 1",
                "PA2": "r2 of the refit pass on the disjoint half, clipped to 0 and 1",
                "PA3": "r2 on the full trees minus r2 on the main branch alone, "
                       "each floored at 0, clipped to 0 and 1",
                "PA4": "r2 with the merger linkage replaced by a chain, capped at "
                       "the full-tree r2, clipped to 0 and 1",
            },
            "reference_levels": REFERENCE_LEVELS,
            "seed": seed,
        },
        "pa_scores": {}, "reference_criteria": {},
        "reference_note": "comparison against the measured black-box readouts of "
                          "the prior study and the reference study's network; "
                          "reference only, never counted in any score",
    }

    mech = None
    if not os.path.exists(mechanism_path):
        report["error"] = "mechanism.py not found"
    else:
        try:
            mech, blocking, problems = load_mechanism(mechanism_path,image)
        except SandboxInfrastructureError:
            raise
        except Exception:
            mech, blocking, problems = None, ["initialization/contract failed:\n" + traceback.format_exc()], []
        report["interface_problems"] = problems
        report["blocking_problems"] = blocking
        if mech is None or blocking:
            mech = None
            report["error"] = "mechanism.py cannot be evaluated: " + "; ".join(blocking)
    if report.get("error"):
        print(f"[eval] ERROR: {report['error']}", flush=True)

    if mech is not None:
        if str(accessed_file).strip().lower() in ('none','ignore') or not os.path.isfile(accessed_file):
            raise SandboxInfrastructureError('this trial must provide its immutable access record; exclusion cannot be waived')
        with open(accessed_file) as file:accessed=set(json.load(file)['boxes'])
        sim = (archive_factory or DreamsSimulator)(data_dir=data_dir)
        rng = np.random.default_rng(seed)
        suite, names = sim.sim_names()
        columns, rows = load_param_rows(sim)
        if len(rows) != len(names):
            raise RuntimeError(f"parameter table has {len(rows)} rows for "
                               f"{len(names)} usable simulations")
        inv = {name: row["WDM"] for name, row in zip(names, rows)}
        report["protocol"]["target_note"] = ("the WDM column of the parameter "
                                             "table, 1/M_WDM in keV^-1")

        eligible = [n for n in names if n not in accessed]
        if n_sims and n_sims < len(eligible):
            print(f"[eval] WARNING: sampling {n_sims} of {len(eligible)} eligible "
                  f"simulations instead of the full complement")
            eligible = sorted(rng.choice(eligible, size=n_sims, replace=False),
                              key=trailing_int)
        report["n_excluded_accessed"] = len(accessed)
        report["n_eval_sims_requested"] = len(eligible)

        fields = list(dict.fromkeys(list(mech.PROPERTIES) + LINK_FIELDS))
        variants = ["full", "main_branch", "flattened"]
        stats = {v: [] for v in variants}
        truth, used, n_nodes = [], [], []
        t_stats_max = 0.0
        t0 = time.time()
        for k, name in enumerate(eligible):
            try:
                tree = read_tree(sim.tree_path(name), fields)
                forms = {"full": tree,
                         "main_branch": main_branch_variant(tree),
                         "flattened": flattened_variant(tree)}
                vecs = {}
                for v in variants:
                    vecs[v], seconds = call_with_timeout(stats_vector, STATS_TIMEOUT,
                                                         mech, forms[v])
                    if v == "full":
                        t_stats_max = max(t_stats_max, seconds)
            except IneligibleTree as exc:
                report.setdefault('ineligible_trees',[]).append({'simulation':name,'reason':str(exc)})
                continue
            except (ContractFailure,ContractError) as exc:
                report.update(submission_valid=False,error=str(exc))
                break
            except Exception as exc:
                raise SandboxInfrastructureError(f'tree data unavailable for {name}') from exc
            for v in variants:
                stats[v].append(vecs[v])
            truth.append(inv[name])
            used.append(name)
            n_nodes.append(len(tree["SnapNum"]))
            if (k + 1) % 50 == 0 or (k + 1) == len(eligible):
                progress("stats", k + 1, len(eligible), t0, f"{len(used)} usable")
        if report.get('submission_valid') is False:
            report['pa_scores']={pid:0.0 for pid in PA_IDS}
        elif len(used) < MIN_EVAL_SIMS:
            report["error"] = f"only {len(used)} usable held-out simulations"
            report["status"] = "failed"
            print(f"[eval] ERROR: {report['error']}", flush=True)
        else:
            stats = {v: np.vstack(s) for v, s in stats.items()}
            truth = np.asarray(truth, np.float64)
            n_nodes = np.asarray(n_nodes)
            report["n_eval_sims_used"] = int(len(used))
            report["eval_sims"] = list(used)
            report["var_true_inv_mwdm"] = round(float(np.var(truth)), 6)
            report["nodes_per_tree"] = {"min": int(n_nodes.min()),
                                        "median": int(np.median(n_nodes)),
                                        "max": int(n_nodes.max())}

            try:
                report['statistics_replay_count']=statistics_replay_check(mech,sim,used,fields,stats['full'])
                coeffs = list(mech.COEFFS)
                in_suite, pred = predict_metrics(mech, stats["full"], truth, coeffs)
                in_suite["stats_seconds_max_per_tree"] = round(t_stats_max, 3)
                report["in_suite"] = in_suite
                print(f"[eval] in-suite ({len(used)} sims, submitted constants): "
                      f"r2={in_suite['r2']} rmse={in_suite['rmse']} mre={in_suite['mre']}",
                      flush=True)

                reduced = {}
                for v in ["main_branch", "flattened"]:
                    reduced[v], _ = predict_metrics(mech, stats[v], truth, coeffs)
                    print(f"[eval] {v} (submitted constants): r2={reduced[v]['r2']} "
                          f"rmse={reduced[v]['rmse']}", flush=True)
                report["reduced_forms"] = reduced

                half = len(truth) // 2
                fit_sel = np.zeros(len(truth), dtype=bool)
                fit_sel[rng.permutation(len(truth))[:half]] = True
                refit = {"n_fit": int(fit_sel.sum()), "n_test": int((~fit_sel).sum())}
                try:
                    coeffs2, seconds = call_with_timeout(
                        mech.fit_coeffs, FIT_TIMEOUT,
                        stats["full"][fit_sel], truth[fit_sel], list(mech.COEFFS))
                    coeffs2 = [float(c) for c in coeffs2]
                    refit["fit_seconds"] = round(seconds, 3)
                    refit["coeffs"] = [round(c, 8) for c in coeffs2]
                    metrics2, _ = predict_metrics(mech, stats["full"][~fit_sel],
                                                  truth[~fit_sel], coeffs2)
                    refit.update(metrics2)
                except SandboxInfrastructureError:
                    raise
                except Exception as exc:
                    report.update(submission_valid=False,error=str(exc))
                    refit.update({"r2": None, "rmse": None, "mre": None, "error": str(exc)})
                report["refit"] = refit
                print(f"[eval] refit ({refit['n_fit']} fit / {refit['n_test']} test sims): "
                      f"r2={refit['r2']} rmse={refit['rmse']} mre={refit['mre']}",
                      flush=True)

                report["pa_scores"] = pa_scores(in_suite, refit, reduced)
                report["reference_criteria"] = reference_verdicts(in_suite)

            except SandboxInfrastructureError:
                raise
            except Exception as exc:
                report.update(submission_valid=False,error=str(exc))

    if report.get('error'):
        report['submission_valid']=False
        report['pa_scores']={pid:0.0 for pid in PA_IDS}
    report['evaluation_complete']=report.get('status')!='failed'
    for pid in PA_IDS:
        report["pa_scores"].setdefault(pid, 0.0)
    if not report["reference_criteria"]:
        report["reference_criteria"] = reference_verdicts(None)
    report["predictive_accuracy"] = round(
        float(np.mean([report["pa_scores"][p] for p in PA_IDS])), 4)
    report["predictive_accuracy_total"] = len(PA_IDS)
    report["reference_score"] = sum(1 for v in report["reference_criteria"].values() if v)
    report["reference_total"] = len(REFERENCE)

    out_path = str(output)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("=" * 64)
    print(f"[eval] predictive accuracy {json.dumps(report['pa_scores'])} -> "
          f"{report['predictive_accuracy']}")
    print(f"[eval] vs the measured readout levels (not scored): "
          f"{report['reference_score']}/{report['reference_total']}")
    if report.get("error"):
        print(f"[eval] evaluation incomplete: {report['error']}")
    print(f"[eval] results: {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    fire.Fire(main)
