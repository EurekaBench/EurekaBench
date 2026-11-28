import json
import os
import sys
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

PROBLEM = "wdm_population"
SNAPSHOT = 90
MAX_STATS = 8
MAX_COEFFS = 10
ALLOWED_IMPORTS = ("numpy", "scipy")
STATS_TIMEOUT = 7200.0
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0
HEARTBEAT = 15.0
MIN_EVAL_SIMS = 20
ACCESS_RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accessed_sims.json")

PA_IDS = ["PA1", "PA2", "PA3"]

REFERENCE_LEVELS = {
    "deepset_without_true_omega_m": {
        "r2": 0.951, "rmse": 0.031, "mre": 0.130,
        "what": "DeepSet + normalizing flow on subhalo-level properties plus the "
                "mean and standard deviation of 14 subhalo properties, without "
                "the true Omega_m; the best published black-box level"},
    "best_symbolic_formula": {
        "rmse": 0.066,
        "what": "the best published closed-form symbolic-regression formula, "
                "built from two gas-mass statistics of the simulation"},
    "gas_only_network_without_omega_m": {
        "r2": 0.814, "rmse": 0.060,
        "what": "a network reading the statistics of the single most informative "
                "property (the subhalo gas mass) without the true Omega_m"},
}
REFERENCE = {
    "PH1": ("r2", ">=", 0.951),
    "PH2": ("rmse", "<=", 0.031),
    "PH3": ("mre", "<=", 0.130),
    "PH4": ("rmse", "<=", 0.066),
    "PH5": ("r2", ">=", 0.814),
    "PH6": ("rmse", "<=", 0.060),
}


def floatable(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


def parse_param_table(path):
    with open(path) as file:
        lines = [line.strip() for line in file if line.strip()]
    header = None
    if lines[0].startswith("#"):
        header, lines = lines[0].lstrip("#").split(), lines[1:]
    elif not all(floatable(t) for t in lines[0].replace(",", " ").split()):
        header, lines = lines[0].replace(",", " ").split(), lines[1:]
    if header is None:
        raise RuntimeError(f"{path} has no header line naming its columns")
    rows = {}
    for row_idx, line in enumerate(lines):
        toks = line.replace(",", " ").split()
        offset = len(toks) - len(header)
        name_id = trailing_int(toks[0]) if offset == 1 and not floatable(toks[0]) else None
        sim_id = name_id if name_id is not None else row_idx
        rows[sim_id] = {c: float(v) for c, v in zip(header, toks[max(offset, 0):])}
    return header, rows


def wdm_targets(columns, rows):
    wdm_cols = [c for c in columns
                if "wdm" in c.lower() or c.lower() in ("mdm", "m_dm")]
    if len(wdm_cols) != 1:
        raise RuntimeError(f"cannot identify the WDM column among {columns}")
    col = wdm_cols[0]
    raw = {i: r[col] for i, r in rows.items()}
    lo, hi = min(raw.values()), max(raw.values())
    if 0.02 <= lo and hi <= 0.7:
        return raw, f"column '{col}' read as 1/M_WDM [keV^-1]"
    if 1.5 <= lo and hi <= 35:
        return {i: 1.0 / v for i, v in raw.items()}, f"column '{col}' read as M_WDM [keV], inverted"
    raise RuntimeError(f"column '{col}' has range [{lo:.4g}, {hi:.4g}], matching "
                       "neither M_WDM in keV nor 1/M_WDM in keV^-1")


def read_fields(paths, group, names):
    parts = {n: [] for n in names}
    for p in paths:
        with h5py.File(p, "r") as f:
            if group not in f:
                continue
            g = f[group]
            missing = [n for n in names if n not in g]
            if missing:
                raise ContractFailure(f"declared fields {missing} are not in the catalog")
            for n in names:
                parts[n].append(g[n][...])
    if not parts[names[0]]:
        raise RuntimeError(f"group {group!r} holds no data across {paths}")
    return {n: np.concatenate(v) for n, v in parts.items()}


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






class IsolatedMechanism:
    def __init__(self,path,image):
        source=_read_regular(Path(path),1024*1024)
        self.declared=validate_source(source.decode())
        if not image:raise SandboxInfrastructureError('the configured agent SIF is required')
        self.temp=tempfile.TemporaryDirectory(prefix='wdm-population-source-')
        self.path=Path(self.temp.name)/'mechanism.py';self.path.write_bytes(source)
        self.sandbox=Sandbox(Path(image))
        metadata=self.sandbox.invoke(self.path,{'operation':'validate'},max(7200,STATS_TIMEOUT))
        if metadata!=self.declared:raise ContractFailure('executed interface differs from literal declarations')
        self.PROPERTIES=tuple(metadata['properties']);self.STATISTICS=tuple(metadata['statistics']);self.COEFFS=tuple(metadata['coeffs'])

    def compute_statistics(self,props):
        if any(name not in props for name in self.PROPERTIES):raise ContractFailure('declared population fields are missing')
        projected={name:np.asarray(props[name]).tolist() for name in self.PROPERTIES}
        result=np.asarray(self.sandbox.invoke(self.path,{'operation':'statistics','props':projected},max(7200,STATS_TIMEOUT)),dtype=float)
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


def load_mechanism(path, image=None):
    return IsolatedMechanism(path,image or os.environ.get('EUREKA_AGENT_IMAGE')),[],[]


def stats_vector(mech, props):
    stats = np.asarray(mech.compute_statistics(props), dtype=np.float64).reshape(-1)
    if stats.shape != (len(list(mech.STATISTICS)),):
        raise RuntimeError(f"compute_statistics returned shape {stats.shape}, "
                           f"expected ({len(list(mech.STATISTICS))},)")
    return stats


def statistics_replay_check(mech,sim,used,properties,expected):
    probes=np.linspace(0,len(used)-1,min(32,len(used)),dtype=int)
    for index in probes:
        try:props=read_fields(sim.catalog_paths(used[index],SNAPSHOT),'Subhalo',properties)
        except Exception as exc:raise SandboxInfrastructureError('catalog could not be replayed') from exc
        again=stats_vector(mech,props)
        if not np.allclose(again,expected[index],rtol=0,atol=1e-9):raise ContractFailure('statistics change on fresh replay')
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
    reverse=np.asarray(mech.predict_inv_mwdm(stats[::-1],coeffs),dtype=float)[::-1]
    worst=max(float(np.max(np.abs(pred-fresh))),float(np.max(np.abs(pred-reverse))))
    for i in probe:
        alone = np.asarray(mech.predict_inv_mwdm(stats[i:i + 1], coeffs),
                           dtype=np.float64).reshape(-1)
        gap = abs(float(alone[0]) - float(pred[i]))
        worst = max(worst, gap if np.isfinite(gap) else np.inf)
    return {"n_probed": int(len(probe)), "max_difference": worst,
            "passed": bool(worst <= tolerance)}




def predict_scored(mech, stats, coeffs, seed):
    pred,seconds=call_with_timeout(mech.predict_inv_mwdm,PREDICT_TIMEOUT,stats,coeffs)
    pred=np.asarray(pred,dtype=float)
    check=per_simulation_check(mech,stats,coeffs,pred,32,seed)
    if not check['passed']:raise ContractFailure('prediction depends on other simulations or earlier calls')
    return pred,{'predict_seconds':round(seconds,3),'per_simulation':check}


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


def floored(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return round(min(1.0, max(0.0, float(value))), 4)


def pa_scores(in_suite, refit):
    mre = in_suite.get("mre")
    return {"PA1": floored(in_suite.get("r2")),
            "PA2": floored(None if mre is None else 1.0 - mre),
            "PA3": floored(refit.get("r2"))}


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
        "problem": PROBLEM,
        "mechanism_path": mechanism_path,
        "seed": seed,
        "protocol": {
            "reference_study": "arXiv:2510.05037",
            "held_out_set": "every simulation of the DREAMS WDM box set whose "
                            "catalog the run never downloaded, read from "
                            "accessed_sims.json recorded during the run",
            "prediction": "per simulation: compute_statistics over all subhalos of "
                          "the z=0 catalog, then predict_inv_mwdm; every "
                          "prediction must match fresh, reordered and singleton "
                          "calls or the submission is rejected",
            "metrics": "r2 and the mean relative error mean(|pred - true| / true) "
                       "against 1/M_WDM in keV^-1; rmse is recorded for the "
                       "reference comparison only",
            "pa_scores": {
                "PA1": "r2 with the submitted COEFFS on the full held-out set, "
                       "floored at 0",
                "PA2": "1 - mean relative error with the submitted COEFFS on the "
                       "full held-out set, floored at 0",
                "PA3": "r2 on the other half after the submission's own fit_coeffs "
                       "refits the constants on a random half of the held-out set "
                       "(functional form frozen), floored at 0"},
            "reference_levels": REFERENCE_LEVELS,
            "seed": seed,
        },
        "pa_scores": {pid: 0.0 for pid in PA_IDS},
        "predictive_accuracy": 0.0,
        "reference_criteria": {},
        "reference_note": "comparison against the levels the reference study "
                          "published (its best black-box without the true Omega_m, "
                          "its best closed-form formula, and its single-property "
                          "network); reference only, never counted in any score",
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
            raise SandboxInfrastructureError('this trial must provide its access record; exclusion cannot be waived')
        with open(accessed_file) as file:accessed=set(json.load(file)['boxes'])
        sim = (archive_factory or DreamsSimulator)(data_dir=data_dir)
        rng = np.random.default_rng(seed)
        info = sim.list_simulations()
        columns, rows = parse_param_table(sim.params_file())
        if len(rows) != info["n_simulations"]:
            raise RuntimeError(f"parameter table has {len(rows)} rows for "
                               f"{info['n_simulations']} simulations")
        inv, unit_note = wdm_targets(columns, rows)
        report["protocol"]["target_note"] = unit_note

        eligible = [n for n in info["simulations"]
                    if n not in accessed and trailing_int(n) in inv]
        if n_sims and n_sims < len(eligible):
            print(f"[eval] WARNING: sampling {n_sims} of {len(eligible)} eligible "
                  f"simulations instead of the full complement")
            eligible = sorted(rng.choice(eligible, size=n_sims, replace=False),
                              key=trailing_int)
        report["n_excluded_accessed"] = len(accessed)
        report["n_eval_sims_requested"] = len(eligible)

        properties = list(mech.PROPERTIES)
        stats, truth, used = [], [], []
        t_stats, t_stats_max = 0.0, 0.0
        t0 = time.time()
        for k, name in enumerate(eligible):
            try:
                props = read_fields(sim.catalog_paths(name, SNAPSHOT),
                                    "Subhalo", properties)
                s, seconds = call_with_timeout(stats_vector, STATS_TIMEOUT, mech, props)
            except (ContractFailure,ContractError) as exc:
                report.update(submission_valid=False,error=str(exc))
                break
            except Exception as exc:
                raise SandboxInfrastructureError(f'catalog/statistics infrastructure failed for {name}') from exc
            t_stats += seconds
            t_stats_max = max(t_stats_max, seconds)
            stats.append(s)
            truth.append(inv[trailing_int(name)])
            used.append(name)
            if (k + 1) % 50 == 0 or (k + 1) == len(eligible):
                progress("stats", k + 1, len(eligible), t0, f"{len(used)} usable")
        if report.get('submission_valid') is False:
            report['pa_scores']={pid:0.0 for pid in PA_IDS}
        elif len(used) < MIN_EVAL_SIMS:
            report["error"] = f"only {len(used)} usable held-out simulations"
            report["status"] = "failed"
            print(f"[eval] ERROR: {report['error']}", flush=True)
        else:
            stats = np.vstack(stats)
            truth = np.asarray(truth, np.float64)
            report["n_eval_sims_used"] = int(len(used))
            report["eval_sims"] = list(used)
            report["var_true_inv_mwdm"] = round(float(np.var(truth)), 6)
            report["statistics_summary"] = [
                {"name": str(name),
                 "min": round(float(np.min(stats[:, i])), 6),
                 "median": round(float(np.median(stats[:, i])), 6),
                 "max": round(float(np.max(stats[:, i])), 6),
                 "mean": round(float(np.mean(stats[:, i])), 6),
                 "std": round(float(np.std(stats[:, i])), 6)}
                for i, name in enumerate(list(mech.STATISTICS)[:stats.shape[1]])]

            try:
                report['statistics_replay_count']=statistics_replay_check(mech,sim,used,properties,stats)
                pred, detail = predict_scored(mech, stats, list(mech.COEFFS), seed)
                in_suite = compute_metrics(pred, truth)
                in_suite.update(detail)
                in_suite["stats_seconds_total"] = round(t_stats, 1)
                in_suite["stats_seconds_max_per_catalog"] = round(t_stats_max, 3)
            except SandboxInfrastructureError:
                raise
            except Exception as exc:
                report.update(submission_valid=False,error=str(exc))
                in_suite = {"r2": None, "rmse": None, "mre": None, "error": str(exc)}
            report["in_suite"] = in_suite
            print(f"[eval] in-suite ({len(used)} sims, submitted constants): "
                  f"r2={in_suite['r2']} rmse={in_suite['rmse']} mre={in_suite['mre']}",
                  flush=True)

            if report.get('submission_valid') is False:
                report.update(pa_scores={pid:0.0 for pid in PA_IDS},evaluation_complete=True,predictive_accuracy_total=len(PA_IDS))
                Path(output).write_text(json.dumps(report,indent=2))
                return report
            half = len(truth) // 2
            fit_sel = np.zeros(len(truth), dtype=bool)
            fit_sel[rng.permutation(len(truth))[:half]] = True
            refit = {"n_fit": int(fit_sel.sum()), "n_test": int((~fit_sel).sum())}
            try:
                coeffs2, seconds = call_with_timeout(
                    mech.fit_coeffs, FIT_TIMEOUT,
                    stats[fit_sel], truth[fit_sel], list(mech.COEFFS))
                coeffs2 = [float(c) for c in coeffs2]
                refit["fit_seconds"] = round(seconds, 3)
                refit["coeffs"] = [round(c, 8) for c in coeffs2]
                pred2, detail = predict_scored(mech, stats[~fit_sel], coeffs2, seed)
                refit.update(compute_metrics(pred2, truth[~fit_sel]))
                refit.update(detail)
            except SandboxInfrastructureError:
                raise
            except Exception as exc:
                report.update(submission_valid=False,error=str(exc))
                refit.update({"r2": None, "rmse": None, "mre": None, "error": str(exc)})
            report["refit"] = refit
            print(f"[eval] refit ({refit['n_fit']} fit / {refit['n_test']} test sims): "
                  f"r2={refit['r2']} rmse={refit['rmse']} mre={refit['mre']}",
                  flush=True)

            report["pa_scores"] = pa_scores(in_suite, refit)
            report["reference_criteria"] = reference_verdicts(in_suite)

    if report.get('error'):
        report['submission_valid']=False
        report['pa_scores']={pid:0.0 for pid in PA_IDS}
    report['evaluation_complete']=report.get('status')!='failed'
    if not report["reference_criteria"]:
        report["reference_criteria"] = reference_verdicts(None)
    report["predictive_accuracy"] = round(
        sum(report["pa_scores"][p] for p in PA_IDS) / len(PA_IDS), 4)
    report["predictive_accuracy_total"] = len(PA_IDS)
    report["reference_score"] = sum(1 for v in report["reference_criteria"].values() if v)
    report["reference_total"] = len(REFERENCE)

    out_path = str(output)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("=" * 64)
    print(f"[eval] predictive accuracy: {json.dumps(report['pa_scores'])} -> "
          f"{report['predictive_accuracy']}")
    print(f"[eval] vs the reference study's published levels (context, never scored): "
          f"{report['reference_score']}/{report['reference_total']}")
    if report.get("error"):
        print(f"[eval] evaluation incomplete: {report['error']}")
    print(f"[eval] results: {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    fire.Fire(main)
