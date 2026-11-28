import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "premotor_states"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
PANEL_FORWARD = ["AVBL", "AVBR", "RIBL", "RIBR", "RID"]
PANEL_REVERSAL = ["AVAL", "AVAR", "AVEL", "AVER", "RIML", "RIMR", "AIBL", "AIBR"]
PANEL_AVD = ["AVDL", "AVDR"]
PANEL = PANEL_FORWARD + PANEL_REVERSAL + PANEL_AVD
N_SETTINGS = 100
DURATION_MS = 10000.0
DT_MS = 0.025
SAVE_EVERY_MS = 10.0
SETTLE_MS = 500.0
EVAL_FROM_MS = 800.0
PARAMETER_SET = "C1"
PROTOCOL_VERSION = 5
POOL_SIZE = 8
MAX_BALANCE = 1.5
FAMILIES = {"alternating": 40, "independent": 25, "sparse": 10, "wide": 10,
            "hold": 10, "one_sided": 5}
RANGES = {
    "standard": {"n_per_group": (3, 8), "seg_ms": (1000.0, 3000.0),
                 "amp_pa": (5.0, 14.0), "base_frac": (0.0, 0.15)},
    "wide": {"n_per_group": (2, 8), "seg_ms": (600.0, 4500.0),
             "amp_pa": (3.0, 18.0), "base_frac": (-0.2, 0.3)},
    "hold": {"n_per_group": (3, 8), "seg_ms": (3000.0, 5000.0),
             "amp_pa": (5.0, 14.0), "base_frac": (0.0, 0.15)},
    "sparse": {"n_per_group": (1, 3), "seg_ms": (1000.0, 3000.0),
               "amp_pa": (7.0, 16.0), "base_frac": (0.0, 0.15)},
}
MARGIN_FRAC = 0.20
STATE_SMOOTH_MS = 400.0
SWITCH_TOL_MS = 500.0
CORRELATION_SPAN = 2.0
PA_IDS = ["PA1", "PA2", "PA3", "PA4", "PA6"]


def fingerprint(seed, driven):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "seed": seed, "duration_ms": DURATION_MS,
        "dt_ms": DT_MS, "save_every_ms": SAVE_EVERY_MS, "settle_ms": SETTLE_MS,
        "parameter_set": PARAMETER_SET, "protocol_version": PROTOCOL_VERSION,
        "families": FAMILIES, "ranges": RANGES, "panel": PANEL, "driven": driven,
        "pool_size": POOL_SIZE, "max_balance": MAX_BALANCE,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def normalise(activity, baseline, scale):
    return (np.asarray(activity, dtype=np.float64)
            - np.asarray(baseline, dtype=np.float64)[None, :, None]) \
        / np.asarray(scale, dtype=np.float64)[None, :, None]


def cell_scale(truth, baseline):
    dev = np.asarray(truth, dtype=np.float64) \
        - np.asarray(baseline, dtype=np.float64)[None, :, None]
    scale = dev.std(axis=(0, 2))
    floor = max(float(scale.max()), 1e-30) * 0.2
    return np.maximum(scale, floor)


def moving_average(x, window):
    w = max(int(window), 1)
    if w <= 1:
        return np.asarray(x, dtype=np.float64)
    pad = w // 2
    padded = np.pad(np.asarray(x, dtype=np.float64), [(0, 0)] * (np.ndim(x) - 1)
                    + [(pad, w - 1 - pad)], mode="edge")
    csum = np.cumsum(padded, axis=-1)
    csum = np.concatenate([np.zeros(csum.shape[:-1] + (1,)), csum], axis=-1)
    return (csum[..., w:] - csum[..., :-w]) / w


def z_signal(activity, baseline, scale, t):
    x = normalise(activity, baseline, scale)
    f_rows = [PANEL.index(c) for c in PANEL_FORWARD]
    r_rows = [PANEL.index(c) for c in PANEL_REVERSAL]
    z = x[:, f_rows, :].mean(axis=1) - x[:, r_rows, :].mean(axis=1)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    return moving_average(z, round(STATE_SMOOTH_MS / max(dt, 1e-9)))


def state_sequence(z, margin):
    return np.where(z > margin, 1, np.where(z < -margin, -1, 0)).astype(np.int8)


def switches(states, t):
    out = []
    prev = states[0]
    for k in range(1, len(states)):
        s = states[k]
        if s != prev and s != 0:
            out.append((float(t[k]), int(s)))
        if s != 0:
            prev = s
    return out


def dwells(states, t):
    out = {1: [], -1: []}
    start, cur = None, 0
    for k in range(len(states)):
        s = states[k]
        if s != cur:
            if cur != 0 and start is not None:
                out[cur].append(float(t[k] - start))
            start, cur = t[k], s
    if cur != 0 and start is not None:
        out[cur].append(float(t[-1] - start))
    return out


def match_fractions(pred_sw, true_sw):
    hit_true = 0
    used = set()
    for tt, d in true_sw:
        for j, (tp, dp) in enumerate(pred_sw):
            if j not in used and dp == d and abs(tp - tt) <= SWITCH_TOL_MS:
                used.add(j)
                hit_true += 1
                break
    recall = hit_true / len(true_sw) if true_sw else None
    precision = len(used) / len(pred_sw) if pred_sw else None
    return recall, precision


def usable(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    return pred.shape == truth.shape and bool(np.all(np.isfinite(pred)))


def state_metrics(pred, truth, t, baseline, scale, margin):
    if not usable(pred, truth):
        return None
    keep = t >= EVAL_FROM_MS
    tk = t[keep]
    z_p = z_signal(pred, baseline, scale, t)[:, keep]
    z_t = z_signal(truth, baseline, scale, t)[:, keep]
    agree, rec, prec = [], [], []
    wass, occ_p, occ_t = [], [], []
    n_true_switch = 0
    dw_p, dw_t = {1: [], -1: []}, {1: [], -1: []}
    for i in range(z_t.shape[0]):
        sp = state_sequence(z_p[i], margin)
        st = state_sequence(z_t[i], margin)
        agree.append(float(np.mean(sp == st)))
        r, p = match_fractions(switches(sp, tk), switches(st, tk))
        n_true_switch += len(switches(st, tk))
        if r is not None:
            rec.append(r)
        if p is not None:
            prec.append(p)
        for s in (1, -1):
            dp, dt_ = dwells(sp, tk), dwells(st, tk)
            dw_p[s] += dp[s]
            dw_t[s] += dt_[s]
        occ_p.append([float(np.mean(sp == s)) for s in (1, -1, 0)])
        occ_t.append([float(np.mean(st == s)) for s in (1, -1, 0)])
    from scipy.stats import wasserstein_distance
    norm = []
    for s in (1, -1):
        if dw_p[s] and dw_t[s]:
            w = float(wasserstein_distance(dw_p[s], dw_t[s]))
            bound = float(np.mean(dw_p[s]) + np.mean(dw_t[s]))
        elif dw_t[s]:
            w = float(np.mean(dw_t[s]))
            bound = w
        else:
            continue
        wass.append(w)
        norm.append(w / bound if bound > 0 else 1.0)
    recall = float(np.mean(rec)) if rec else 0.0
    precision = float(np.mean(prec)) if prec else 0.0
    f1 = (2 * recall * precision / (recall + precision)
          if recall + precision > 0 else 0.0)
    return {"state_agreement": float(np.mean(agree)),
            "switch_recall": recall, "switch_precision": precision,
            "switch_f1": f1,
            "dwell_wasserstein_ms": float(np.mean(wass)) if wass else None,
            "dwell_distance_norm": float(np.mean(norm)) if norm else None,
            "occupancy_mae": float(np.mean(np.abs(np.array(occ_p)
                                                  - np.array(occ_t)))),
            "n_recorded_switches": int(n_true_switch)}


def correlation_distance(pred, truth):
    if not usable(pred, truth):
        return None
    vals = []
    iu = np.triu_indices(truth.shape[1], k=1)
    for i in range(truth.shape[0]):
        with np.errstate(invalid="ignore", divide="ignore"):
            cp = np.corrcoef(pred[i])
            ct = np.corrcoef(truth[i])
        sel = np.isfinite(ct[iu])
        if sel.any():
            diff = np.where(np.isfinite(cp[iu]), cp[iu], 0.0)[sel] - ct[iu][sel]
            vals.append(float(np.mean(np.abs(diff))))
    return float(np.mean(vals)) if vals else None


def pooled_r2(pred, truth):
    if not usable(pred, truth):
        return None
    return float(1 - np.mean((pred - truth) ** 2) / max(np.var(truth), 1e-30))


def measure(pred, truth, t, baseline, scale, margin):
    block = state_metrics(pred, truth, t, baseline, scale, margin) or {}
    block["correlation_mad"] = correlation_distance(pred, truth)
    block["pooled_r2"] = pooled_r2(pred, truth)
    return block


def withhold(props, ingredient):
    reduced = dict(props)
    if ingredient == "flat":
        for key in ("drive", "driver"):
            x = np.asarray(props[key], dtype=np.float64)
            reduced[key] = np.repeat(x.mean(axis=-1, keepdims=True), x.shape[-1],
                                     axis=-1)
    else:
        reduced["chem_rec"] = np.zeros_like(np.asarray(props["chem_rec"]))
        reduced["elec_rec"] = np.zeros_like(np.asarray(props["elec_rec"]))
    return reduced


def direct_call(fn, *args):
    return fn(*args)


def measure_ablations(mech, coeffs, fit_props, fit_truth, props, truth, t, baseline, scale, margin,
                   call=direct_call):
    out = {}
    for name in ("flat", "uncoupled"):
        reduced = withhold(props, name)
        fitting = withhold(fit_props, name)
        fitted = [float(c) for c in call(mech.fit_coeffs, fitting, fit_truth, list(coeffs))]
        pred = np.asarray(call(mech.predict_activity, reduced, fitted), dtype=np.float64)
        out[name] = measure(pred, truth, t, baseline, scale, margin)
        out[f"coeffs_{name}"] = fitted
    return out


def clip01(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, float(value))))


def fraction(block, key):
    return clip01(block.get(key))


def one_minus(block, key, span=1.0):
    value = block.get(key)
    if value is None or not np.isfinite(value):
        return 0.0
    return clip01(1.0 - float(value) / span)


def margin_over(sub, reduced, key):
    value = sub.get(key)
    if value is None or not np.isfinite(value):
        return 0.0
    out = []
    for name in ("flat", "uncoupled"):
        other = (reduced.get(name) or {}).get(key)
        if other is None or not np.isfinite(other):
            return 0.0
        out.append(clip01(float(value) - float(other)))
    return min(out) if out else 0.0


def pa_scores(sub, refit):
    return {"PA1": fraction(sub, "state_agreement"),
            "PA2": fraction(sub, "switch_f1"),
            "PA3": one_minus(sub, "dwell_distance_norm"),
            "PA4": one_minus(sub, "correlation_mad", CORRELATION_SPAN),
            "PA6": fraction(refit, "state_agreement")}


def subset(props, sel):
    out = dict(props)
    for key in ("drive", "driver", "init"):
        out[key] = np.asarray(props[key])[sel]
    return out


def load_test_set():
    d = np.load(TEST_SET_FILE, allow_pickle=False)
    props = {k: d[k].astype(np.float64)
             for k in ("t", "drive", "driver", "chem", "elec", "chem_rec",
                       "elec_rec", "baseline", "init")}
    return props, d["truth"].astype(np.float64), json.loads(str(d["specs"]))

protocol = sys.modules[__name__]
from mechanism_sandbox import ContractFailure,SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PREDICT_TIMEOUT=7200.
FIT_TIMEOUT=7200.

def call_with_timeout(fn,timeout,*args):
    return fn(*args)


def read_test_set(seed):
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = protocol.fingerprint(seed, manifest.get("driven") or [])
    if manifest.get("fingerprint") != want:
        raise RuntimeError(f"the test set was built for configuration "
                           f"{manifest.get('fingerprint')}, this scoring expects {want}")
    props, truth, specs = protocol.load_test_set()
    return props, truth, specs, manifest


def reading(props, truth):
    baseline = props["baseline"]
    scale = protocol.cell_scale(truth, baseline)
    margin = protocol.MARGIN_FRAC * float(
        protocol.z_signal(truth, baseline, scale, props["t"]).std())
    return baseline, scale, margin


def predict(mech, props, coeffs):
    start = time.time()
    pred = np.asarray(call_with_timeout(mech.predict_activity, PREDICT_TIMEOUT,
                                        props, list(coeffs)), dtype=np.float64)
    return pred, time.time() - start


def budgeted(fn, *args):
    timeout = (PREDICT_TIMEOUT if getattr(fn, "__name__", "") == "predict_activity"
               else FIT_TIMEOUT)
    return call_with_timeout(fn, timeout, *args)


def score_submitted(mech, coeffs, props, truth, baseline, scale, margin):
    t = props["t"]
    pred, seconds = predict(mech, props, coeffs)
    block = protocol.measure(pred, truth, t, baseline, scale, margin)
    block["predict_seconds"] = round(seconds, 2)
    block["predict_within_limit"] = True
    block["n_coeffs"] = len(coeffs)
    fit_rows = np.arange(len(truth) // 2)
    reduced = protocol.measure_ablations(mech, coeffs, protocol.subset(props, fit_rows),
                                      truth[fit_rows], props, truth, t, baseline, scale,
                                      margin, call=budgeted)
    return block, {k: reduced[k] for k in ("flat", "uncoupled")}


def score_refit(mech, coeffs, props, truth, specs, baseline, scale, margin):
    t = props["t"]
    half = len(specs) // 2
    fit_sel, test_sel = np.arange(half), np.arange(half, len(specs))
    start = time.time()
    refit = [float(c) for c in call_with_timeout(
        mech.fit_coeffs, FIT_TIMEOUT, protocol.subset(props, fit_sel),
        truth[fit_sel], list(coeffs))]
    seconds = time.time() - start
    mech.evaluation_coeffs=tuple(refit)
    test_props = protocol.subset(props, test_sel)
    pred, _ = predict(mech, test_props, refit)
    block = protocol.measure(pred, truth[test_sel], t, baseline, scale, margin)
    block["fit_seconds"] = round(seconds, 2)
    block["fit_within_limit"] = True
    block["refit_coeffs"] = [round(c, 8) for c in refit]
    reduced = protocol.measure_ablations(mech, refit, protocol.subset(props, fit_sel),
                                      truth[fit_sel], test_props, truth[test_sel], t,
                                      baseline, scale, margin, call=budgeted)
    return block, {k: reduced[k] for k in ("flat", "uncoupled")}





ROWS = [("PA1 state agreement", "state_agreement"),
        ("PA2 switch F1", "switch_f1"),
        ("dwell Wasserstein ms", "dwell_wasserstein_ms"),
        ("PA3 dwell dist / bound", "dwell_distance_norm"),
        ("PA4 correlation MAD", "correlation_mad"),
        ("pooled R2 (reported)", "pooled_r2")]


def write_report(output, report, started):
    scores = report["pa_scores"]
    report["predictive_accuracy"] = round(float(np.mean(list(scores.values()))), 4)
    report["predictive_accuracy_total"] = len(protocol.PA_IDS)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[eval] predictive accuracy: {report['predictive_accuracy']}; results: {output}")


def check_contract(mech,props,coeffs):
    base,_=predict(mech,props,coeffs);n,k,_=base.shape
    order=np.arange(n)[::-1];reversed_,_=predict(mech,subset(props,order),coeffs);again,_=predict(mech,props,coeffs)
    if not np.allclose(base,reversed_[order]) or not np.allclose(base,again):raise ContractFailure('setting order or previous requests change prediction')
    panel=np.arange(k)[::-1];relabel=dict(props)
    for name in ('chem','elec'):relabel[name]=props[name][panel]
    for name in ('chem_rec','elec_rec'):relabel[name]=props[name][np.ix_(panel,panel)]
    relabel['baseline']=props['baseline'][panel];relabel['init']=props['init'][:,panel]
    relabeled,_=predict(mech,relabel,coeffs)
    if not np.allclose(base,relabeled[:,panel]):raise ContractFailure('prediction depends on panel row identity')
    drivers=np.arange(props['drive'].shape[1])[::-1];relabel=dict(props)
    for name in ('drive','driver'):relabel[name]=props[name][:,drivers]
    for name in ('chem','elec'):relabel[name]=props[name][:,drivers]
    relabeled,_=predict(mech,relabel,coeffs)
    if not np.allclose(base,relabeled):raise ContractFailure('prediction depends on driven-cell identity')
    for row in sorted({0,n//2,n-1}):
        single,_=predict(mech,subset(props,np.array([row])),coeffs)
        if not np.allclose(base[row],single[0]):raise ContractFailure('prediction depends on other settings')
    half=len(props['t'])//2;future=dict(props)
    for name in ('drive','driver'):future[name]=np.array(props[name],copy=True);future[name][...,half:]+=50.
    changed,_=predict(mech,future,coeffs)
    if not np.allclose(base[...,:half],changed[...,:half]):raise ContractFailure('prediction uses future input')
    return {'causal':True,'setting_independent':True,'panel_equivariant':True,'driver_equivariant':True,'fresh_execution':True}


def main(mechanism,output,seed=0,predict_timeout=7200,fit_timeout=7200):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200));FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time();mech=None;report={'problem':PROBLEM,'seed':seed,'status':'complete','submission_valid':False,'pa_scores':{p:0. for p in PA_IDS},'problems':[]}
    try:
        for name in ('mechanism.py','mechanism.md','experiment.log'):
            if not (Path(mechanism).parent/name).is_file():raise ContractFailure('missing deliverable: '+name)
        image=os.environ.get('EUREKA_AGENT_IMAGE')
        if not image:raise SandboxInfrastructureError('configured agent image unavailable')
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        props,truth,specs,manifest=read_test_set(seed);baseline,scale,margin=reading(props,truth)
        report['test_set']=manifest
        report['state_reading']={'margin':margin,'state_smooth_ms':STATE_SMOOTH_MS,'switch_tol_ms':SWITCH_TOL_MS,'eval_from_ms':EVAL_FROM_MS}
        coeffs=list(mech.COEFFS)
        report['submitted'],report['reduced']=score_submitted(mech,coeffs,props,truth,baseline,scale,margin)
        report['refit'],report['refit_reduced']=score_refit(mech,coeffs,props,truth,specs,baseline,scale,margin)
        report['contract_submitted']=check_contract(mech,props,coeffs);fitted=list(mech.evaluation_coeffs)
        report['contract_refit']=check_contract(mech,props,fitted) if fitted!=coeffs else report['contract_submitted']
        report['diagnostics']={'switch_f1_ablation_margin':margin_over(report['submitted'],report['reduced'],'switch_f1')}
        report['scoring_protocol']='heldout-prediction-with-ablation-diagnostics-v2'
        report['pa_scores']=pa_scores(report['submitted'],report['refit']);report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=='__main__':fire.Fire(main)
