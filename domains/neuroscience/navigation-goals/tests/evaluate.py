import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "navigation_goals"

SENSORY = ["AWCL", "AWCR"]
FIRST_LAYER = ["AIAL", "AIAR", "AIBL", "AIBR", "AIYL", "AIYR", "AIZL", "AIZR"]
INTEGRATOR = ["RIAL", "RIAR"]
HUB = ["RIML", "RIMR", "AVEL", "AVER", "RIBL", "RIBR"]
COMMAND = ["AVAL", "AVAR", "AVBL", "AVBR"]
HEAD_MOTOR = ["SMDDL", "SMDDR", "SMDVL", "SMDVR", "RIVL", "RIVR"]
PANEL = SENSORY + FIRST_LAYER + INTEGRATOR + HUB + COMMAND + HEAD_MOTOR
REORIENTATION_PLUS = ["AVAL", "AVAR"]
REORIENTATION_MINUS = ["AVBL", "AVBR"]
STEERING_PLUS = ["RIAL"]
STEERING_MINUS = ["RIAR"]
READOUT_TAU_MS = 200.0
PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
SIGNALS = ("reorientation", "steering")
PA_IDS = ("PA1", "PA2", "PA3", "PA4", "PA5", "PA6", "PA7", "PA8")
N_SETTINGS = 100
N_UNSEEN = 33
DURATION_MS = 9000.0
DT_MS = 0.05
SAVE_EVERY_MS = 5.0
PARAMETER_SET = "C1"
MIN_PA = 2.5
MAX_PA = 6.0
FLAT_NAME = "flat_drive"
SLOW_NAME = "slow_drive"
SLOW_TAU_MS = 3000.0
SLOW_COMPONENT_TAU_MS = 2000.0
PERSISTENCE_FACTOR = 2.0
BELOW_ZERO_FRACTION = 0.30


def fingerprint(seed):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "n_unseen": N_UNSEEN, "seed": seed,
        "duration_ms": DURATION_MS, "dt_ms": DT_MS, "save_every_ms": SAVE_EVERY_MS,
        "parameter_set": PARAMETER_SET, "protocol_version": 6,
        "readout_tau_ms": READOUT_TAU_MS, "panel": PANEL,
        "min_pa": MIN_PA, "max_pa": MAX_PA,
        "steering_cells": [STEERING_PLUS, STEERING_MINUS],
        "reorientation_cells": [REORIENTATION_PLUS, REORIENTATION_MINUS],
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def usable(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    return pred.shape == truth.shape and bool(np.isfinite(pred).all())


def pooled_r2(pred, truth):
    if not usable(pred, truth):
        return None
    denom = float(np.var(truth))
    if denom <= 0:
        return None
    return float(1.0 - np.mean((np.asarray(pred, dtype=np.float64) - truth) ** 2)
                 / denom)


def per_setting_r2(pred, truth):
    if not usable(pred, truth):
        return None
    out = []
    for i in range(truth.shape[0]):
        denom = float(np.var(truth[i]))
        if denom > 0:
            out.append(1.0 - float(np.mean((pred[i] - truth[i]) ** 2)) / denom)
    return out or None


def per_setting_median_r2(pred, truth):
    values = per_setting_r2(pred, truth)
    return float(np.median(values)) if values else None


def below_zero_fraction(pred, truth):
    values = per_setting_r2(pred, truth)
    if not values:
        return None
    return float(np.mean(np.asarray(values) < 0.0))


def onepole(x, tau_ms, dt):
    alpha = float(np.exp(-dt / max(tau_ms, dt)))
    out = np.empty_like(np.asarray(x, dtype=np.float64))
    run = np.zeros(out.shape[:-1])
    x = np.asarray(x, dtype=np.float64)
    for k in range(x.shape[-1]):
        run = alpha * run + (1.0 - alpha) * x[..., k]
        out[..., k] = run
    return out


def step_ms(t):
    t = np.asarray(t, dtype=np.float64).ravel()
    return float(np.median(np.diff(t))) if t.size > 1 else 1.0


def slow_component_r2(pred, truth, t):
    if not usable(pred, truth):
        return None
    dt = step_ms(t)
    return pooled_r2(onepole(pred, SLOW_COMPONENT_TAU_MS, dt),
                     onepole(truth, SLOW_COMPONENT_TAU_MS, dt))


def autocorr_halflife(x, t):
    x = np.asarray(x, dtype=np.float64)
    dt = step_ms(t)
    out = []
    for row in x:
        row = row - row.mean()
        denom = float(np.dot(row, row))
        if denom <= 0:
            continue
        n = row.size
        span = max(int(n // 2), 2)
        corr = np.correlate(row, row, mode="full")[n - 1: n - 1 + span] / denom
        below = np.flatnonzero(corr < 0.5)
        out.append(float(below[0]) * dt if below.size else float(span) * dt)
    return float(np.median(out)) if out else None


def withhold(props, ingredient):
    reduced = dict(props)
    stim = np.asarray(props["stim"], dtype=np.float64)
    if ingredient == "flat":
        reduced["stim"] = np.broadcast_to(stim.mean(axis=2, keepdims=True),
                                          stim.shape).copy()
    else:
        reduced["stim"] = onepole(stim, SLOW_TAU_MS, step_ms(props["t"]))
    return reduced


def predict_both(mech,props,coeffs):
    return mech.predict(props,coeffs)


SCORING_PROTOCOL = "heldout-prediction-with-ablation-diagnostics-v2"


def measure_ablations(mech, coeffs, fit_props, fit_targets, score_props, score_targets, unseen):
    """Refit the submission's reduced forms on fitting settings only."""
    out = {}
    for name, ingredient in ((FLAT_NAME, "flat"), (SLOW_NAME, "slow")):
        reduced_fit = withhold(fit_props, ingredient)
        fitted = [float(c) for c in mech.fit_coeffs(reduced_fit, fit_targets, list(coeffs))]
        reduced_score = withhold(score_props, ingredient)
        pred = predict_both(mech, reduced_score, fitted)
        out[name] = block(pred, score_targets, score_props["t"], unseen)
        out[f"coeffs_{name}"] = fitted
    return out


def block(pred, targets, t, unseen):
    both_pred = np.concatenate([pred[s] for s in SIGNALS], axis=0)
    both_true = np.concatenate([targets[s] for s in SIGNALS], axis=0)
    both_unseen = np.concatenate([unseen for _ in SIGNALS], axis=0)
    out = {
        "pooled_both": pooled_r2(both_pred, both_true),
        "unseen_family_both": pooled_r2(both_pred[both_unseen],
                                        both_true[both_unseen]),
        "pooled": {s: pooled_r2(pred[s], targets[s]) for s in SIGNALS},
        "per_setting_median": {s: per_setting_median_r2(pred[s], targets[s])
                               for s in SIGNALS},
        "below_zero_fraction": {s: below_zero_fraction(pred[s], targets[s])
                                for s in SIGNALS},
        "unseen_family": {s: pooled_r2(pred[s][unseen], targets[s][unseen])
                          for s in SIGNALS},
        "seen_family": {s: pooled_r2(pred[s][~unseen], targets[s][~unseen])
                        for s in SIGNALS},
        "slow_reorientation": slow_component_r2(pred["reorientation"],
                                                targets["reorientation"], t),
        "persistence": {
            "predicted_halflife_ms": {
                "steps": autocorr_halflife(pred["reorientation"][~unseen], t),
                "rotating": autocorr_halflife(pred["reorientation"][unseen], t)},
            "recorded_halflife_ms": {
                "steps": autocorr_halflife(targets["reorientation"][~unseen], t),
                "rotating": autocorr_halflife(targets["reorientation"][unseen], t)},
        },
    }
    return out


def clip01(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, float(value))))


def dig(block, path):
    out = block
    for key in path:
        out = (out or {}).get(key) if isinstance(out, dict) else None
    return out


def prediction_score(measured, path):
    return clip01(dig(measured, path))


def per_setting_score(measured):
    median = measured.get("per_setting_median") or {}
    below = measured.get("below_zero_fraction") or {}
    out = []
    for signal in SIGNALS:
        share = below.get(signal)
        if share is None or not np.isfinite(share):
            return 0.0
        out.append(min(clip01(median.get(signal)),
                       clip01(1.0 - float(share) / BELOW_ZERO_FRACTION)))
    return min(out) if out else 0.0


def persistence_score(measured):
    persistence = measured.get("persistence") or {}
    got = persistence.get("predicted_halflife_ms") or {}
    want = persistence.get("recorded_halflife_ms") or {}
    out = []
    for family in ("steps", "rotating"):
        a, b = got.get(family), want.get(family)
        if a is None or b is None or a <= 0 or b <= 0:
            return 0.0
        out.append(clip01(1.0 - abs(np.log(float(a) / float(b)))
                          / np.log(PERSISTENCE_FACTOR)))
    return min(out) if out else 0.0


def pa_scores(measured, refit=None):
    measured = measured or {}
    out = {
        "PA1": prediction_score(measured, ("pooled_both",)),
        "PA2": prediction_score(measured, ("pooled", "reorientation")),
        "PA3": prediction_score(measured, ("pooled", "steering")),
        "PA4": per_setting_score(measured),
        "PA5": persistence_score(measured),
        "PA6": prediction_score(measured, ("unseen_family_both",)),
        "PA7": prediction_score(measured, ("slow_reorientation",)),
    }
    if refit is None:
        out["PA8"] = 0.0
    else:
        out["PA8"] = prediction_score(refit,
                                       ("pooled_both",))
    return {pa: float(out[pa]) for pa in PA_IDS}


def subset(props, sel):
    out = dict(props)
    out["stim"] = np.asarray(props["stim"])[sel]
    return out


def load_test_set():
    data = np.load(TEST_SET_FILE)
    props = {"t": np.asarray(data["t"], dtype=np.float64),
             "stim": np.asarray(data["stim"], dtype=np.float64),
             "stim_cells": list(SENSORY)}
    targets = {s: np.asarray(data[s], dtype=np.float64) for s in SIGNALS}
    unseen = np.asarray(data["unseen"], dtype=bool)
    return props, targets, unseen



protocol = sys.modules[__name__]
from mechanism_sandbox import ContractFailure,SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PREDICT_TIMEOUT=7200.
FIT_TIMEOUT=7200.


def call_with_timeout(fn,timeout,*args):
    # Only trusted proxies/functions reach here; each proxy call enforces its
    # own fresh OS-process execution deadline. Never run submitted Python here.
    return fn(*args)


def read_test_set(seed):
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = protocol.fingerprint(seed)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(f"the test set was built for configuration "
                           f"{manifest.get('fingerprint')}, this scoring expects {want}")
    props, targets, unseen = protocol.load_test_set()
    return props, targets, unseen, manifest


def predict(mech, props, coeffs):
    start = time.time()
    pred = call_with_timeout(protocol.predict_both, PREDICT_TIMEOUT, mech, props,
                             list(coeffs))
    return pred, time.time() - start


def score_submitted(mech, coeffs, props, targets, unseen):
    fit = np.arange(len(props["stim"])) % 2 == 0
    ablations = protocol.measure_ablations(
        mech, coeffs, protocol.subset(props, fit),
        {s: targets[s][fit] for s in protocol.SIGNALS}, props, targets, unseen)
    pred, seconds = predict(mech, props, coeffs)
    block = protocol.block(pred, targets, props["t"], unseen)
    block["reduced_runs"] = {name: ablations[name]
                             for name in (protocol.FLAT_NAME, protocol.SLOW_NAME)}
    block["predict_seconds"] = round(seconds, 2)
    block["predict_within_limit"] = True
    block["n_coeffs"] = len(coeffs)
    return block


def score_refit(mech, coeffs, props, targets, unseen):
    fit = np.arange(len(props["stim"])) % 2 == 0
    fit_props = protocol.subset(props, fit)
    fit_targets = {s: targets[s][fit] for s in protocol.SIGNALS}
    start = time.time()
    refit = [float(c) for c in call_with_timeout(
        mech.fit_coeffs, FIT_TIMEOUT, fit_props, fit_targets, list(coeffs))]
    seconds = time.time() - start
    mech.evaluation_coeffs = tuple(refit)
    other = protocol.subset(props, ~fit)
    other_targets = {s: targets[s][~fit] for s in protocol.SIGNALS}
    ablations = protocol.measure_ablations(
        mech, refit, fit_props, fit_targets, other, other_targets, unseen[~fit])
    pred, _ = predict(mech, other, refit)
    block = protocol.block(pred, other_targets, props["t"], unseen[~fit])
    block["reduced_runs"] = {name: ablations[name]
                             for name in (protocol.FLAT_NAME, protocol.SLOW_NAME)}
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
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"pa_scores": scores, "error": report.get("error"),
                      "results": str(output)}))


def check_contract(mech,props,coeffs):
    base,_=predict(mech,props,coeffs)
    altered=dict(props);altered["stim"]=np.array(props["stim"],copy=True)
    half=altered["stim"].shape[2]//2;altered["stim"][:,:,half:]+=50.
    future,_=predict(mech,altered,coeffs)
    order=np.arange(props["stim"].shape[0])[::-1]
    reverse,_=predict(mech,subset(props,order),coeffs)
    repeated,_=predict(mech,props,coeffs)
    for signal in SIGNALS:
        if not np.allclose(base[signal][:,:half],future[signal][:,:half]):raise ContractFailure("prediction uses future stimulus")
        if not np.allclose(base[signal],reverse[signal][order]) or not np.allclose(base[signal],repeated[signal]):raise ContractFailure("row order or fresh execution changes prediction")
    for row in sorted({0,len(order)//2,len(order)-1}):
        single,_=predict(mech,subset(props,np.array([row])),coeffs)
        if any(not np.allclose(base[s][row],single[s][0]) for s in SIGNALS):raise ContractFailure("prediction depends on other settings")
    return {"causal":True,"setting_independent":True,"fresh_execution":True}


def main(mechanism,output,seed=0,predict_timeout=7200,fit_timeout=7200):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200));FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time();mech=None
    report={"problem":PROBLEM,"seed":seed,"status":"complete","submission_valid":False,
            "pa_scores":{p:0. for p in PA_IDS},"problems":[]}
    try:
        parent=Path(mechanism).parent
        missing=[name for name in ("mechanism.py","mechanism.md","experiment.log") if not (parent/name).is_file()]
        if missing:raise ContractFailure("missing deliverables: "+", ".join(missing))
        image=os.environ.get("EUREKA_AGENT_IMAGE")
        if not image:raise SandboxInfrastructureError("the configured agent image is unavailable")
        props,targets,unseen,manifest=read_test_set(seed)
        report["scoring_protocol"]=SCORING_PROTOCOL
        report["ablation_source"]="submission input ablations measured against held-out recordings; diagnostic only"
        report["test_set"]=manifest
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        coeffs=list(mech.COEFFS)
        report["submitted"]=score_submitted(mech,coeffs,props,targets,unseen)
        report["refit"]=score_refit(mech,coeffs,props,targets,unseen)
        report["contract_submitted"]=check_contract(mech,props,coeffs)
        fitted=list(mech.evaluation_coeffs)
        report["contract_refit"]=check_contract(mech,props,fitted) if fitted!=coeffs else report["contract_submitted"]
        report["submission_valid"]=True
        report["pa_scores"]=pa_scores(report["submitted"],report["refit"])
    except ContractFailure as exc:
        report["error"]=str(exc);report["problems"].append(str(exc))
    except Exception as exc:
        report["status"]="failed";report["error"]=f"{type(exc).__name__}: {exc}"
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=="__main__":fire.Fire(main)
