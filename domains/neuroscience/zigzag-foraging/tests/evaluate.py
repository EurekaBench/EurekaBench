import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "zigzag_foraging"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
CALIBRATION_FILE = TEST_SET_DIR / "calibration.npz"
SENSORY = ["AWAL", "AWAR", "AWCL", "AWCR", "ASEL", "ASER", "ASHL", "ASHR",
           "ASKL", "ASKR", "ASJL", "ASJR", "ASGL", "ASGR"]
INTERNEURONS = ["AIAL", "AIAR", "AIBL", "AIBR", "AIYL", "AIYR", "AIZL", "AIZR",
                "RIAL", "RIAR", "RIBL", "RIBR", "RIML", "RIMR", "RIS", "RID",
                "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER",
                "PVCL", "PVCR"]
HEAD_MOTOR = ["SMDDL", "SMDDR", "SMDVL", "SMDVR", "SMBDL", "SMBDR", "SMBVL", "SMBVR",
              "RMDL", "RMDR", "RMDDL", "RMDDR", "RMDVL", "RMDVR",
              "RMED", "RMEV", "RMEL", "RMER", "RIVL", "RIVR"]
CORD_MOTOR = ([f"DA{i}" for i in range(1, 10)] + [f"VA{i}" for i in range(1, 13)]
              + [f"DB{i}" for i in range(1, 8)] + [f"VB{i}" for i in range(1, 12)]
              + [f"DD{i}" for i in range(1, 7)] + [f"VD{i}" for i in range(1, 14)])
CELLS = SENSORY + INTERNEURONS + HEAD_MOTOR + CORD_MOTOR
PANEL = HEAD_MOTOR + CORD_MOTOR
VARIANTS = {"intact": [], "no_gap": ["^.+-.+_GJ$"],
            "no_chem": ["^[A-Za-z0-9]+-[A-Za-z0-9]+$"]}
PARAM_OVERRIDES = {"neuron_to_neuron_elec_syn_gbase": "0.09 nS"}
N_SETTINGS = 100
DURATION_MS = 4000.0
DT_MS = 0.025
SAVE_EVERY_MS = 5.0
SETTLE_MS = 400.0
GUARD_MS = 300.0
PARAMETER_SET = "C1"
PROTOCOL_VERSION = 2
RESPONSE_FLOOR = 1e-8
FAMILIES = {"standard": 40, "wide": 12, "subset": 15, "no_gap": 17, "no_chem": 16}
RANGES = {"standard": {"swing_pa": (2.0, 7.0), "swing_period_ms": (600.0, 1500.0),
                       "level_pa": (0.0, 6.0), "drift_pa": (0.0, 4.0),
                       "drift_periods": (4.0, 10.0)},
          "wide": {"swing_pa": (1.0, 10.0), "swing_period_ms": (450.0, 2000.0),
                   "level_pa": (0.0, 9.0), "drift_pa": (0.0, 6.0),
                   "drift_periods": (3.0, 12.0)}}
PA_IDS = [f"PA{i}" for i in range(1, 8)]


def fingerprint(seed):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "seed": seed, "duration_ms": DURATION_MS,
        "dt_ms": DT_MS, "save_every_ms": SAVE_EVERY_MS, "settle_ms": SETTLE_MS,
        "parameter_set": PARAMETER_SET, "protocol_version": PROTOCOL_VERSION,
        "families": FAMILIES, "ranges": RANGES, "cells": CELLS, "panel": PANEL,
        "variants": VARIANTS, "param_overrides": PARAM_OVERRIDES,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def moving_average(x, window):
    w = max(int(window), 1)
    if w <= 1:
        return np.array(x, dtype=np.float64)
    pad = w // 2
    padded = np.pad(np.asarray(x, dtype=np.float64), [(0, 0)] * (np.ndim(x) - 1)
                    + [(pad, w - 1 - pad)], mode="edge")
    csum = np.cumsum(padded, axis=-1)
    csum = np.concatenate([np.zeros(csum.shape[:-1] + (1,)), csum], axis=-1)
    return (csum[..., w:] - csum[..., :-w]) / w


def usable(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    return pred.shape == truth.shape and bool(np.all(np.isfinite(pred)))


def scored_window(t):
    return t >= SETTLE_MS + GUARD_MS


def pooled_r2(pred, truth, t):
    if not usable(pred, truth):
        return None
    w = scored_window(t)
    p, y = pred[..., w], truth[..., w]
    return float(1 - np.mean((p - y) ** 2) / max(np.var(y), 1e-30))


def swing_components(x, t, period_ms):
    w = scored_window(t)
    y = x[:, w] - x[:, w].mean(axis=1, keepdims=True)
    ang = 2 * np.pi * t[w] / period_ms
    c = (y * np.cos(ang)).mean(axis=1)
    s = (y * np.sin(ang)).mean(axis=1)
    return 2 * np.hypot(c, s), np.arctan2(-s, c)


def recorded_range(x, t):
    w = scored_window(t)
    return np.percentile(x[:, w], 95, axis=1) - np.percentile(x[:, w], 5, axis=1)


def swing_table(activity, props):
    n = activity.shape[0]
    amp = np.zeros(activity.shape[:2])
    phase = np.zeros(activity.shape[:2])
    for i in range(n):
        amp[i], phase[i] = swing_components(activity[i], props["t"],
                                            props["swing_period_ms"][i])
    return amp, phase


def swing_weights(truth, props):
    amp, phase = swing_table(truth, props)
    rng = np.stack([recorded_range(truth[i], props["t"]) for i in range(truth.shape[0])])
    return np.where(rng > RESPONSE_FLOOR, np.maximum(amp, 0.0), 0.0), amp, phase


def weighted_mean(values, weights):
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    keep = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not keep.any():
        return None
    return float(np.sum(v[keep] * w[keep]) / np.sum(w[keep]))


def weighted_corr(a, b, weights):
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if keep.sum() < 3:
        return None
    x, y, w = x[keep], y[keep], w[keep]
    total = np.sum(w)
    mx, my = np.sum(w * x) / total, np.sum(w * y) / total
    vx, vy = np.sum(w * (x - mx) ** 2), np.sum(w * (y - my) ** 2)
    if vx <= 0 or vy <= 0:
        return 0.0
    return float(np.sum(w * (x - mx) * (y - my)) / np.sqrt(vx * vy))


def concordance(p_phase, y_phase, weights):
    d = np.angle(np.exp(1j * (np.asarray(p_phase, dtype=np.float64)
                              - np.asarray(y_phase, dtype=np.float64))))
    return weighted_mean(np.cos(d), weights)


def swing_amplitude_r(pred, truth, props):
    if not usable(pred, truth):
        return None, 0
    w, amp_true, _ = swing_weights(truth, props)
    amp_pred, _ = swing_table(pred, props)
    return weighted_corr(amp_pred, amp_true, w), int((w > 0).sum())


def swing_phase_concordance(pred, truth, props):
    if not usable(pred, truth):
        return None, 0
    w, _, ph_true = swing_weights(truth, props)
    _, ph_pred = swing_table(pred, props)
    return concordance(ph_pred, ph_true, w), int((w > 0).sum())


def slow_components(pred, truth, props):
    t = props["t"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    w = scored_window(t)
    slow_p, slow_y = [], []
    for i in range(truth.shape[0]):
        window = round(2 * props["swing_period_ms"][i] / max(dt, 1e-9))
        slow_p.append(moving_average(pred[i], window)[:, w])
        slow_y.append(moving_average(truth[i], window)[:, w])
    return np.stack(slow_p), np.stack(slow_y)


def slow_r2(pred, truth, props):
    if not usable(pred, truth):
        return None
    p, y = slow_components(pred, truth, props)
    return float(1 - np.mean((p - y) ** 2) / max(np.var(y), 1e-30))


def reduced_rows(specs):
    return np.array([i for i, s in enumerate(specs) if s["variant"] != "intact"])


def intact_rows(specs):
    return np.array([i for i, s in enumerate(specs) if s["variant"] == "intact"])


def removal_sign_share(pred, truth, props, specs):
    out = {"no_gap": None, "no_chem": None, "n_cases": {}}
    if not usable(pred, truth):
        return out
    amp_true, _ = swing_table(truth, props)
    amp_pred, _ = swing_table(pred, props)
    by_index = {s["index"]: i for i, s in enumerate(specs)}
    for variant in ("no_gap", "no_chem"):
        right, weight, n = [], [], 0
        for i, s in enumerate(specs):
            if s["variant"] != variant or s["twin"] not in by_index:
                continue
            j = by_index[s["twin"]]
            if any(abs(s[k] - specs[j][k]) > 1e-9
                   for k in ("swing_pa", "level_pa", "drift_pa")):
                continue
            d_true = amp_true[i] - amp_true[j]
            d_pred = amp_pred[i] - amp_pred[j]
            right.append((np.sign(d_pred) == np.sign(d_true)).astype(np.float64))
            weight.append(np.abs(d_true))
            n += int(d_true.size)
        out[variant] = (weighted_mean(np.concatenate(right), np.concatenate(weight))
                        if right else None)
        out["n_cases"][variant] = n
    return out


def reduce_props(props, ingredient):
    reduced = dict(props)
    if ingredient == "flat":
        stim = np.asarray(props["stim"], dtype=np.float64)
        reduced["stim"] = np.repeat(stim.mean(axis=-1, keepdims=True), stim.shape[-1],
                                    axis=-1)
    elif ingredient == "merged":
        elec = np.asarray(props["elec"], dtype=np.float64)
        reduced["chem"] = np.asarray(props["chem"], dtype=np.float64) + elec
        reduced["elec"] = np.zeros_like(elec)
    else:
        raise ValueError(ingredient)
    return reduced


def measure_ablations(mech, coeffs, fit_props, fit_truth, score_props):
    out = {}
    for name, ingredient in (("flat_stimulus", "flat"), ("merged_wiring", "merged")):
        fitted = [float(c) for c in mech.fit_coeffs(reduce_props(fit_props, ingredient),
                                                    fit_truth, list(coeffs))]
        pred = np.asarray(mech.predict_activity(reduce_props(score_props, ingredient),
                                                fitted), dtype=np.float64)
        out[name] = {"pred": pred, "coeffs": fitted}
    return out


def measures(pred, truth, props, specs):
    t = props["t"]
    intact, reduced = intact_rows(specs), reduced_rows(specs)
    ok = usable(pred, truth)
    amp_r, n_amp = swing_amplitude_r(pred, truth, props)
    ph_c, n_ph = swing_phase_concordance(pred, truth, props)
    sign = removal_sign_share(pred, truth, props, specs)
    return {
        "pooled_r2": pooled_r2(pred, truth, t),
        "intact_pooled_r2": (pooled_r2(pred[intact], truth[intact], t)
                             if ok and len(intact) else None),
        "reduced_pooled_r2": (pooled_r2(pred[reduced], truth[reduced], t)
                              if ok and len(reduced) else None),
        "slow_r2": slow_r2(pred, truth, props),
        "swing_amplitude_r": amp_r,
        "swing_phase_concordance": ph_c,
        "removal_sign_no_gap": sign.get("no_gap"),
        "removal_sign_no_chem": sign.get("no_chem"),
        "n_swing_cases": n_amp, "n_phase_cases": n_ph,
        "n_removal_cases": sign.get("n_cases"),
        "n_intact": int(len(intact)), "n_reduced": int(len(reduced)),
    }


def measure(pred, truth, props, specs, baselines=None):
    block = measures(pred, truth, props, specs)
    if baselines is not None:
        block["input_ablations"] = {
            name: dict(measures(b["pred"], truth, props, specs), coeffs=b["coeffs"])
            for name, b in baselines.items()}
    return block


NO_INFORMATION = {"pooled_r2": 0.0, "intact_pooled_r2": 0.0, "reduced_pooled_r2": 0.0,
                  "slow_r2": 0.0, "swing_amplitude_r": 0.0,
                  "swing_phase_concordance": 0.0,
                  "removal_sign_no_gap": 0.5, "removal_sign_no_chem": 0.5}
PA_MEASURES = (("PA1", "submitted", ("intact_pooled_r2",)),
               ("PA2", "submitted", ("swing_amplitude_r",)),
               ("PA3", "submitted", ("swing_phase_concordance",)),
               ("PA4", "submitted", ("slow_r2",)),
               ("PA5", "submitted", ("reduced_pooled_r2",)),
               ("PA6", "submitted", ("removal_sign_no_gap",)),
               ("PA7", "refit", ("pooled_r2",)))


def normalised(value, floor):
    if value is None or not np.isfinite(value):
        return 0.0
    b = float(floor)
    if b >= 1.0:
        return 0.0
    return float(min(1.0, max(0.0, (float(value) - b) / (1.0 - b))))


def pa_scores(submitted, refit):
    blocks = {"submitted": submitted or {}, "refit": refit or {}}
    out = {}
    for pid, which, names in PA_MEASURES:
        block = blocks[which]
        values = [normalised(block.get(name), NO_INFORMATION[name]) for name in names]
        out[pid] = round(min(values) if values else 0.0, 4)
    return out


def scoring():
    return {"rule": "(m - b) / (1 - b), clipped to [0, 1], where m is the measure the "
                    "criterion is read on and b is the fixed no-information floor: "
                    "0.5 for PA6 sign agreement and 0 for the other PA criteria. "
                    "Reduced runs are recorded as diagnostics and do not set the score floor",
            "no_information": dict(NO_INFORMATION),
            "measures": {pid: {"block": which, "read_on": list(names)}
                         for pid, which, names in PA_MEASURES}}


def split_halves(n):
    idx = np.arange(n)
    return idx[idx % 2 == 0], idx[idx % 2 == 1]


def subset(props, sel):
    out = dict(props)
    for key in ("stim", "swing_period_ms", "chem", "elec", "baseline"):
        out[key] = props[key][sel]
    return out


def load_test_set():
    d = np.load(TEST_SET_FILE, allow_pickle=False)
    specs = json.loads(str(d["specs"]))
    variants = sorted(VARIANTS)
    vidx = np.array([variants.index(s["variant"]) for s in specs])
    props = {"t": d["t"].astype(np.float64),
             "stim": d["stim"].astype(np.float64),
             "swing_period_ms": d["swing_period_ms"].astype(np.float64),
             "chem": d["chem_variants"].astype(np.float64)[vidx],
             "elec": d["elec_variants"].astype(np.float64)[vidx],
             "stim_index": d["stim_index"].astype(int),
             "panel_index": d["panel_index"].astype(int),
             "baseline": d["baseline"].astype(np.float64)}
    return props, d["truth"].astype(np.float64), specs


def load_calibration():
    if not CALIBRATION_FILE.is_file():
        return None
    d = np.load(CALIBRATION_FILE, allow_pickle=False)
    specs = json.loads(str(d["specs"]))
    variants = sorted(VARIANTS)
    vidx = np.array([variants.index(s["variant"]) for s in specs])
    props = {"t": d["t"].astype(np.float64),
             "stim": d["stim"].astype(np.float64),
             "swing_period_ms": d["swing_period_ms"].astype(np.float64),
             "chem": d["chem_variants"].astype(np.float64)[vidx],
             "elec": d["elec_variants"].astype(np.float64)[vidx],
             "stim_index": d["stim_index"].astype(int),
             "panel_index": d["panel_index"].astype(int),
             "baseline": d["baseline"].astype(np.float64)}
    return props, d["truth"].astype(np.float64), specs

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
    want = protocol.fingerprint(seed)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(f"the test set was built for configuration "
                           f"{manifest.get('fingerprint')}, this scoring expects {want}")
    props, truth, specs = protocol.load_test_set()
    return props, truth, specs, manifest


def fitting_set(props, truth, specs):
    calibration = protocol.load_calibration()
    if calibration is not None:
        return calibration[0], calibration[1], "calibration settings"
    even = protocol.split_halves(len(specs))[0]
    return protocol.subset(props, even), truth[even], "even half of the test set"


def predict(mech, props, coeffs):
    start = time.time()
    pred = np.asarray(call_with_timeout(mech.predict_activity, PREDICT_TIMEOUT,
                                        props, list(coeffs)), dtype=np.float64)
    return pred, time.time() - start


def score_submitted(mech, coeffs, props, truth, specs):
    fit_props, fit_truth, source = fitting_set(props, truth, specs)
    start = time.time()
    fitted = [float(c) for c in call_with_timeout(mech.fit_coeffs, FIT_TIMEOUT, fit_props,
                                                  fit_truth, list(coeffs))]
    fit_seconds = time.time() - start
    mech.submitted_evaluation_coeffs=tuple(fitted)
    start = time.time()
    baselines = protocol.measure_ablations(mech, coeffs, fit_props, fit_truth, props)
    baseline_seconds = time.time() - start
    pred, seconds = predict(mech, props, fitted)
    block = protocol.measure(pred, truth, props, specs, baselines)
    block["predict_seconds"] = round(seconds, 2)
    block["predict_within_limit"] = True
    block["fit_seconds"] = round(fit_seconds, 2)
    block["fit_within_limit"] = True
    block["ablation_seconds"] = round(baseline_seconds, 2)
    block["ablations_refit_on"] = source
    block["submission_refit_on"] = source
    block["submitted_coeffs"] = [round(c, 8) for c in coeffs]
    block["fitted_coeffs"] = [round(c, 8) for c in fitted]
    block["n_coeffs"] = len(coeffs)
    return block


def score_refit(mech, coeffs, props, truth, specs):
    fit_sel, test_sel = protocol.split_halves(len(specs))
    fit_props, fit_truth = protocol.subset(props, fit_sel), truth[fit_sel]
    start = time.time()
    refit = [float(c) for c in call_with_timeout(mech.fit_coeffs, FIT_TIMEOUT, fit_props,
                                                 fit_truth, list(coeffs))]
    seconds = time.time() - start
    mech.refit_evaluation_coeffs=tuple(refit)
    test_props = protocol.subset(props, test_sel)
    test_specs = [specs[i] for i in test_sel]
    baselines = protocol.measure_ablations(mech, coeffs, fit_props, fit_truth, test_props)
    pred, _ = predict(mech, test_props, refit)
    block = protocol.measure(pred, truth[test_sel], test_props, test_specs, baselines)
    block["fit_seconds"] = round(seconds, 2)
    block["fit_within_limit"] = True
    block["refit_coeffs"] = [round(c, 8) for c in refit]
    return block









def write_report(output, report, started):
    scores = report["pa_scores"]
    report["predictive_accuracy"] = round(
        float(np.mean([scores[pid] for pid in protocol.PA_IDS])), 4)
    report["predictive_accuracy_total"] = len(protocol.PA_IDS)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[eval] predictive accuracy: {report['predictive_accuracy']}; results: {output}")


def check_contract(mech,props,coeffs):
    base,_=predict(mech,props,coeffs);n,k,_=base.shape
    order=np.arange(n)[::-1];reverse,_=predict(mech,subset(props,order),coeffs);again,_=predict(mech,props,coeffs)
    if not np.allclose(base,reverse[order]) or not np.allclose(base,again):raise ContractFailure('setting order or previous requests change prediction')
    cells=np.arange(props['chem'].shape[1])[::-1];inverse=np.argsort(cells);relabel=dict(props)
    for name in ('chem','elec'):relabel[name]=props[name][:,cells,:][:,:,cells]
    for name in ('stim_index','panel_index'):relabel[name]=inverse[props[name]]
    relabeled,_=predict(mech,relabel,coeffs)
    if not np.allclose(base,relabeled):raise ContractFailure('prediction depends on circuit cell identity')
    panel=np.arange(k)[::-1];relabel=dict(props);relabel['panel_index']=props['panel_index'][panel];relabel['baseline']=props['baseline'][:,panel]
    relabeled,_=predict(mech,relabel,coeffs)
    if not np.allclose(base,relabeled[:,panel]):raise ContractFailure('prediction depends on panel order')
    sensory=np.arange(len(props['stim_index']))[::-1];relabel=dict(props);relabel['stim']=props['stim'][:,sensory];relabel['stim_index']=props['stim_index'][sensory]
    relabeled,_=predict(mech,relabel,coeffs)
    if not np.allclose(base,relabeled):raise ContractFailure('prediction depends on sensory row identity')
    for row in sorted({0,n//2,n-1}):
        single,_=predict(mech,subset(props,np.array([row])),coeffs)
        if not np.allclose(base[row],single[0]):raise ContractFailure('prediction depends on other settings')
    half=len(props['t'])//2;future=dict(props);future['stim']=np.array(props['stim'],copy=True);future['stim'][...,half:]+=50.
    changed,_=predict(mech,future,coeffs)
    if not np.allclose(base[...,:half],changed[...,:half]):raise ContractFailure('prediction uses future stimulus')
    if not np.intersect1d(props['stim_index'],props['panel_index']).size:
        disconnected=dict(props);disconnected['chem']=np.zeros_like(props['chem']);disconnected['elec']=np.zeros_like(props['elec'])
        driven,_=predict(mech,disconnected,coeffs);disconnected['stim']=np.zeros_like(props['stim']);undriven,_=predict(mech,disconnected,coeffs)
        if not np.allclose(driven,undriven):raise ContractFailure('sensory stimulus bypasses the delivered wiring')
    return {'causal':True,'setting_independent':True,'cell_identity_free':True,'wiring_required':True,'fresh_execution':True}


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
        props,truth,specs,manifest=read_test_set(seed);report['test_set']=manifest;report['scoring']=scoring()
        coeffs=list(mech.COEFFS);report['submitted']=score_submitted(mech,coeffs,props,truth,specs);report['refit']=score_refit(mech,coeffs,props,truth,specs)
        submitted=list(mech.submitted_evaluation_coeffs);refit=list(mech.refit_evaluation_coeffs)
        report['contract_submitted']=check_contract(mech,props,submitted);report['contract_refit']=check_contract(mech,props,refit) if refit!=submitted else report['contract_submitted']
        report['pa_scores']=pa_scores(report['submitted'],report['refit']);report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=='__main__':fire.Fire(main)
