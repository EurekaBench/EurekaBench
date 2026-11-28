import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "biological_networks"

SENSORY = ["AWCL", "AWCR"]
FIRST_LAYER = ["AIAL", "AIAR", "AIBL", "AIBR", "AIYL", "AIYR", "AIZL", "AIZR"]
INTEGRATOR = ["RIAL", "RIAR"]
COMMAND = ["AVAL", "AVAR", "AVBL", "AVBR"]
HEAD_MOTOR = ["SMDDL", "SMDDR", "SMDVL", "SMDVR", "RIVL", "RIVR"]
PANEL = SENSORY + FIRST_LAYER + INTEGRATOR + COMMAND + HEAD_MOTOR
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
PA_MEASURES = (("PA1", "pooled"), ("PA2", "per_setting_median"),
               ("PA3", "learning_effect"), ("PA4", "unseen_family"))
PA_IDS = tuple(pid for pid, _ in PA_MEASURES)
N_STATES = 3
N_PROTOCOLS = 32
N_UNSEEN_PROTOCOLS = 10
N_SETTINGS = N_PROTOCOLS * N_STATES
DURATION_MS = 4000.0
DT_MS = 0.05
SAVE_EVERY_MS = 2.0
PARAMETER_SET = "C1"
FACTOR_EARLY = 0.2
FACTOR_LATE = 0.2


def fingerprint(seed):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "n_states": N_STATES, "seed": seed,
        "n_protocols": N_PROTOCOLS, "n_unseen_protocols": N_UNSEEN_PROTOCOLS,
        "duration_ms": DURATION_MS, "dt_ms": DT_MS, "save_every_ms": SAVE_EVERY_MS,
        "parameter_set": PARAMETER_SET, "factor_early": FACTOR_EARLY,
        "factor_late": FACTOR_LATE, "protocol_version": 5,
        "readout_tau_ms": READOUT_TAU_MS,
        "panel": PANEL, "steering_cells": [STEERING_PLUS, STEERING_MINUS],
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


def per_setting_median_r2(pred, truth):
    if not usable(pred, truth):
        return None
    out = []
    for i in range(truth.shape[0]):
        denom = float(np.var(truth[i]))
        if denom > 0:
            out.append(1.0 - float(np.mean((pred[i] - truth[i]) ** 2)) / denom)
    return float(np.median(out)) if out else None


def learning_effect(pred, truth, states, protocol):
    if not usable(pred, truth):
        return None
    got, want = [], []
    for p in np.unique(protocol):
        rows = np.flatnonzero(protocol == p)
        base = rows[states[rows] == 0]
        if base.size == 0:
            continue
        for row in rows:
            if states[row] == 0:
                continue
            got.append(pred[row] - pred[base[0]])
            want.append(truth[row] - truth[base[0]])
    if not got:
        return None
    return pooled_r2(np.stack(got), np.stack(want))


def measure(pred, targets, states, protocol, unseen):
    block = {}
    for key, fn in (("pooled", lambda p, y: pooled_r2(p, y)),
                    ("per_setting_median", lambda p, y: per_setting_median_r2(p, y))):
        block[key] = {s: fn(pred[s], targets[s]) for s in SIGNALS}
    block["learning_effect"] = {
        s: learning_effect(pred[s], targets[s], states, protocol) for s in SIGNALS}
    block["unseen_family"] = {
        s: pooled_r2(pred[s][unseen], targets[s][unseen]) for s in SIGNALS}
    block["seen_family"] = {
        s: pooled_r2(pred[s][~unseen], targets[s][~unseen]) for s in SIGNALS}
    return block


def normalized(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, float(value))))


def pa_scores(block):
    return {pid: round(float(np.mean([normalized((block.get(key) or {}).get(s))
                                      for s in SIGNALS])), 4)
            for pid, key in PA_MEASURES}


def fit_split(protocol):
    keep = np.unique(protocol)[::2]
    fit = np.isin(protocol, keep)
    return fit, ~fit


def subset(props, sel):
    out = dict(props)
    out["stim"] = props["stim"][sel]
    out["learning_state"] = props["learning_state"][sel]
    return out


def load_test_set():
    data = np.load(TEST_SET_FILE)
    props = {"t": np.asarray(data["t"], dtype=np.float64),
             "stim": np.asarray(data["stim"], dtype=np.float64),
             "stim_cells": list(SENSORY),
             "learning_state": np.asarray(data["learning_state"], dtype=np.int64)}
    targets = {s: np.asarray(data[s], dtype=np.float64) for s in SIGNALS}
    states = props["learning_state"]
    protocol = np.asarray(data["protocol"], dtype=np.int64)
    unseen = np.asarray(data["unseen"], dtype=bool)
    return props, targets, states, protocol, unseen



protocol = sys.modules[__name__]

from mechanism_sandbox import ContractFailure, SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0


def timed(label, settings, fn, timeout, *args):
    # fn is a trusted proxy. Its OS sandbox enforces execution time, including
    # interpreter/container startup; staging and JSON decoding are outside it.
    print(f"[eval] {label}: {settings} settings, sandbox budget {timeout:g}s",flush=True)
    return fn(*args)


def read_test_set(seed):
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = protocol.fingerprint(seed)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(f"the test set was built for configuration "
                           f"{manifest.get('fingerprint')}, this scoring expects {want}")
    props, targets, states, protocol_of, unseen = protocol.load_test_set()
    return props, targets, states, protocol_of, unseen, manifest


def predict(mech,props,coeffs):
    started=time.monotonic()
    result=mech.predict(props,coeffs)
    return result,time.monotonic()-started


def score_submitted(mech, coeffs, props, targets, states, protocol_of, unseen):
    fit_sel, score_sel = protocol.fit_split(protocol_of)
    start = time.time()
    fitted = [float(c) for c in timed(
        "fit_coeffs", int(fit_sel.sum()), mech.fit_coeffs, FIT_TIMEOUT,
        protocol.subset(props, fit_sel),
        {s: targets[s][fit_sel] for s in protocol.SIGNALS}, list(coeffs))]
    fit_seconds = time.time() - start
    scored_props = protocol.subset(props, score_sel)
    pred, seconds = predict(mech, scored_props, fitted)
    block = protocol.measure(pred, {s: targets[s][score_sel] for s in protocol.SIGNALS},
                             states[score_sel], protocol_of[score_sel],
                             unseen[score_sel])
    block["fit_seconds"] = round(fit_seconds, 2)
    block["fit_within_limit"] = True
    block["predict_seconds"] = round(seconds, 2)
    block["predict_within_limit"] = True
    block["n_coeffs"] = len(coeffs)
    block["n_fit_settings"] = int(fit_sel.sum())
    block["n_scored_settings"] = int(score_sel.sum())
    return block


def causal_check(mech, coeffs, props):
    half = props["stim"].shape[2] // 2
    altered = dict(props)
    stim = np.array(props["stim"], dtype=np.float64)
    stim[:, :, half:] += 50.0
    altered["stim"] = stim
    base, _ = predict(mech, props, coeffs)
    other, _ = predict(mech, altered, coeffs)
    return {s: bool(np.allclose(base[s][:, :half], other[s][:, :half]))
            for s in protocol.SIGNALS}


def independence_check(mech, coeffs, props, row=0):
    whole,_=predict(mech,props,coeffs)
    states=np.asarray(props["learning_state"])
    rows=sorted({int(row),*(int(np.flatnonzero(states==state)[0]) for state in np.unique(states))})
    result={name:True for name in SIGNALS}
    for index in rows:
        single=subset(props,np.array([index]))
        alone,_=predict(mech,single,coeffs)
        for name in SIGNALS:
            result[name]=result[name] and bool(np.allclose(whole[name][index],alone[name][0]))
    return result


def write_report(output, report, started):
    scores = report.get("pa_scores") or {}
    report["predictive_accuracy"] = (round(sum(scores.values()) / len(scores), 4)
                                     if scores else 0.0)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"pa_scores": scores, "error": report.get("error"),
                      "results": str(output)}))


def main(mechanism, output, seed=0, predict_timeout=7200, fit_timeout=7200):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200))
    FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time()
    report={"problem":PROBLEM,"seed":seed,"status":"complete","submission_valid":False,
            "pa_scores":{p:0. for p in PA_IDS},"problems":[]}
    mech=None
    try:
        parent=Path(mechanism).parent
        missing=[name for name in ("mechanism.py","mechanism.md","experiment.log") if not (parent/name).is_file()]
        if missing:raise ContractFailure("missing deliverables: "+", ".join(missing))
        image=os.environ.get("EUREKA_AGENT_IMAGE")
        if not image:raise SandboxInfrastructureError("the configured agent image is unavailable")
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        props,targets,states,protocol_of,unseen,manifest=read_test_set(seed)
        report["test_set"]=manifest
        coeffs=list(mech.COEFFS)
        block=score_submitted(mech,coeffs,props,targets,states,protocol_of,unseen)
        report["submitted"]=block
        coeffs=list(mech.fitted_coeffs)
        report["coefficient_state_checked"]="refitted"
        report["causal"]=causal_check(mech,coeffs,props)
        report["setting_independent"]=independence_check(mech,coeffs,props)
        if not all(report["causal"].values()) or not all(report["setting_independent"].values()):
            raise ContractFailure("causality or setting independence check failed")
        reverse=np.arange(props["stim"].shape[0])[::-1]
        base,_=predict(mech,props,coeffs)
        repeated,_=predict(mech,props,coeffs)
        backwards,_=predict(mech,subset(props,reverse),coeffs)
        if any(not np.allclose(base[s],repeated[s],rtol=1e-9,atol=1e-9) or not np.allclose(base[s],backwards[s][reverse],rtol=1e-9,atol=1e-9) for s in SIGNALS):
            raise ContractFailure("fresh-execution or row-order independence check failed")
        report["submission_valid"]=True
        report["pa_scores"]=pa_scores(block)
    except ContractFailure as exc:
        report["error"]=str(exc);report["problems"].append(str(exc))
    except Exception as exc:
        report["status"]="failed";report["error"]=f"{type(exc).__name__}: {exc}"
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=="__main__":
    fire.Fire(main)
