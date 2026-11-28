import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "visual_object_properties"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
ALLOWED_IMPORTS = ("numpy", "scipy")
MAX_COEFFS = 10
PROPERTIES = {
    "animacy": ("property_lives_mean",),
    "real_world_size": ("size_mean",),
    "naturalness": ("property_natural_mean",),
    "preciousness": ("property_precious_mean",),
    "ability_to_move": ("property_moves_mean",),
    "ability_to_be_moved": ("property_be-moved_mean",),
    "heaviness": ("property_heavy_mean",),
    "pleasantness": ("property_pleasant_mean",),
    "arousal": ("property_arousal_mean",),
    "manipulability": ("property_grasp_mean", "property_hold_mean"),
    "cuteness": ("cuteness",),
}
ANIMACY = "animacy"
ANIMATE_ABOVE = 4.0
N_REFERENCE = 100
N_HELDOUT = 100
ANIMATE_SHARE = 0.4
IMAGES_PER_OBJECT = 3
IMAGE_S = 3.0
FPS = 8
FRAME = 224
STIMULUS_VERSION = 1
PANEL_GROUPS = ("Ventral Stream Visual Cortex", "MT+ Complex and Neighboring Visual Areas")
PANEL_AREAS = ("PHA1", "PHA2", "PHA3")
PA_IDS = ["PA1", "PA2", "PA3"]
PA_KEYS = {"PA1": "all", "PA2": "animate", "PA3": "inanimate"}
PA_LABELS = {"PA1": "median R2, all held-out objects",
             "PA2": "median R2, animate held-out objects",
             "PA3": "median R2, inanimate held-out objects"}
PROTOCOL_VERSION = 2


def stimulus_config():
    return {"images_per_object": IMAGES_PER_OBJECT, "image_s": IMAGE_S, "fps": FPS,
            "frame": FRAME, "transcribe": False, "stimulus_version": STIMULUS_VERSION}


def build_config(seed):
    return {"seed": int(seed), "n_reference": N_REFERENCE, "n_heldout": N_HELDOUT,
            "animate_share": ANIMATE_SHARE, "animate_above": ANIMATE_ABOVE,
            "properties": {k: list(v) for k, v in PROPERTIES.items()},
            "stimulus": stimulus_config(), "panel_groups": list(PANEL_GROUPS),
            "panel_areas": list(PANEL_AREAS), "protocol_version": PROTOCOL_VERSION}


def fingerprint(seed):
    payload = json.dumps(build_config(seed), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def location_r2(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape or truth.ndim != 2 or truth.shape[0] < 3 \
            or not np.all(np.isfinite(pred)):
        return None
    residual = ((pred - truth) ** 2).sum(axis=0)
    total = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    out = np.full(truth.shape[1], np.nan)
    varies = total > 1e-12
    out[varies] = 1.0 - residual[varies] / total[varies]
    return out


def median_r2(pred, truth, rows=None):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if rows is not None:
        if pred.ndim != 2 or pred.shape[0] != truth.shape[0]:
            return None
        pred, truth = pred[rows], truth[rows]
    r2 = location_r2(pred, truth)
    if r2 is None or not np.isfinite(r2).any():
        return None
    return float(np.median(r2[np.isfinite(r2)]))


def animate_rows(properties, names):
    return np.flatnonzero(np.asarray(properties)[:, list(names).index(ANIMACY)] > ANIMATE_ABOVE)


def inanimate_rows(properties, names):
    return np.flatnonzero(np.asarray(properties)[:, list(names).index(ANIMACY)] <= ANIMATE_ABOVE)


def scores_of(pred, props, truth):
    names = [str(n) for n in props["property_names"]]
    pred = np.asarray(pred, dtype=np.float64)
    return {"all": median_r2(pred, truth),
            "animate": median_r2(pred, truth, animate_rows(props["properties"], names)),
            "inanimate": median_r2(pred, truth, inanimate_rows(props["properties"], names))}


def floored(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def run_scores(block):
    return {"PA1": floored(block.get("all")), "PA2": floored(block.get("animate")),
            "PA3": floored(block.get("inanimate"))}


def criteria(submitted, refit):
    a, b = run_scores(submitted or {}), run_scores(refit or {})
    return {pid: round(0.5 * (a[pid] + b[pid]), 6) for pid in PA_IDS}


def subset(props, rows):
    out = dict(props)
    out["properties"] = np.asarray(props["properties"])[rows]
    return out


def score_of(scores):
    return float(np.mean([float(scores.get(pid) or 0.0) for pid in PA_IDS]))


def load_test_set(out_dir=TEST_SET_DIR):
    d = np.load(Path(out_dir) / TEST_SET_FILE.name, allow_pickle=False)
    props = {"property_names": d["property_names"],
             "properties": d["properties"].astype(np.float64),
             "reference_properties": d["reference_properties"].astype(np.float64),
             "reference_response": d["reference_response"].astype(np.float64)}
    info = {"heldout_ids": [str(u) for u in d["heldout_ids"]],
            "reference_ids": [str(u) for u in d["reference_ids"]], "panel": d["panel"]}
    return props, d["truth"].astype(np.float64), info

protocol = sys.modules[__name__]
from mechanism_sandbox import ContractFailure,SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PROBLEM = protocol.PROBLEM

PREDICT_TIMEOUT=7200.
FIT_TIMEOUT=7200.

def call_with_timeout(fn,timeout,*args):
    return fn(*args)


def read_test_set(seed):
    if not (protocol.TEST_SET_FILE.is_file() and protocol.TEST_SET_MANIFEST.is_file()):
        raise RuntimeError(f"no test set at {protocol.TEST_SET_FILE}")
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = protocol.fingerprint(seed)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(
            f"the test set on disk was built for configuration "
            f"{manifest.get('fingerprint')}, this scoring expects {want}. Rebuild it and "
            f"rescore every run scored against the old one.")
    props, truth = protocol.load_test_set(protocol.TEST_SET_DIR)[:2]
    return props, truth, manifest


def timed(label, fn, timeout, *args):
    objects = (np.asarray(args[0]["properties"]).shape[0]
               if args and isinstance(args[0], dict) else 0)
    print(f"[eval] {label}: {objects} objects, budget {timeout:.0f}s ...", flush=True)
    start = time.time()
    try:
        out = call_with_timeout(fn, timeout, *args)
    except Exception as exc:
        print(f"[eval] {label}: {type(exc).__name__} after {time.time() - start:.1f}s",
              flush=True)
        raise
    print(f"[eval] {label}: done in {time.time() - start:.1f}s", flush=True)
    return out


def score_block(mech, coeffs, props, truth, label):
    start = time.time()
    pred = np.asarray(timed(label, mech.predict_response, PREDICT_TIMEOUT,
                            props, list(coeffs)), dtype=np.float64)
    seconds = time.time() - start
    block = protocol.scores_of(pred, props, truth)
    block["prediction_shape"] = list(pred.shape)
    block["expected_shape"] = list(truth.shape)
    block["predict_seconds"] = round(seconds, 2)
    block["n_coeffs"] = len(coeffs)
    return block


def score_refit(mech, coeffs, props, truth):
    half = truth.shape[0] // 2
    fit_rows, test_rows = np.arange(half), np.arange(half, truth.shape[0])
    start = time.time()
    refit = [float(c) for c in timed(
        "fit_coeffs (refit half)", mech.fit_coeffs, FIT_TIMEOUT,
        protocol.subset(props, fit_rows), truth[fit_rows], list(coeffs))]
    seconds = time.time() - start
    block = score_block(mech, refit, protocol.subset(props, test_rows), truth[test_rows],
                        "predict_response (refit)")
    block["fit_seconds"] = round(seconds, 2)
    block["refit_coeffs"] = [round(c, 8) for c in refit]
    return block


def data_context(manifest):
    return {"encoding_model": (manifest or {}).get("encoding_model_context"),
            "source": str(protocol.TEST_SET_MANIFEST)}



def write_report(output, report, started):
    scores = report["pa_scores"]
    report["predictive_accuracy"] = round(protocol.score_of(scores), 6)
    report["n_criteria"] = len(protocol.PA_IDS)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[eval] predictive accuracy: {report['predictive_accuracy']}; results: {output}")


def check_contract(mech,props,coeffs):
    base=mech.predict_response(props,coeffs);n,p=base.shape
    rows=np.arange(n)[::-1]
    if not np.allclose(base,mech.predict_response(subset(props,rows),coeffs)[rows]) or not np.allclose(base,mech.predict_response(props,coeffs)):raise ContractFailure('object order or previous requests change prediction')
    panel=np.arange(p)[::-1];relabel=dict(props);relabel['reference_response']=props['reference_response'][:,panel]
    if not np.allclose(base,mech.predict_response(relabel,coeffs)[:,panel]):raise ContractFailure('prediction depends on cortical location identity')
    refs=np.arange(len(props['reference_properties']))[::-1];relabel=dict(props)
    for name in ('reference_properties','reference_response'):relabel[name]=props[name][refs]
    if not np.allclose(base,mech.predict_response(relabel,coeffs)):raise ContractFailure('prediction depends on reference-object row identity')
    for row in sorted({0,n//2,n-1}):
        if not np.allclose(base[row],mech.predict_response(subset(props,np.array([row])),coeffs)[0]):raise ContractFailure('prediction depends on other held-out objects')
    return {'object_independent':True,'location_identity_free':True,'reference_order_independent':True,'fresh_execution':True}


def main(mechanism,output,seed=0,predict_timeout=None,fit_timeout=None):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200));FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time();mech=None;report={'problem':PROBLEM,'seed':seed,'status':'complete','submission_valid':False,'pa_scores':{p:0. for p in PA_IDS},'problems':[]}
    try:
        for name in ('mechanism.py','mechanism.md','experiment.log'):
            if not (Path(mechanism).parent/name).is_file():raise ContractFailure('missing deliverable: '+name)
        image=os.environ.get('EUREKA_AGENT_IMAGE')
        if not image:raise SandboxInfrastructureError('configured agent image unavailable')
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        props,truth,manifest=read_test_set(seed);report['test_set']=manifest;report['data_context']=data_context(manifest)
        coeffs=list(mech.COEFFS);report['submitted']=score_block(mech,coeffs,props,truth,'predict_response');report['refit']=score_refit(mech,coeffs,props,truth)
        report['contract_submitted']=check_contract(mech,props,coeffs);fitted=list(mech.fitted_coeffs)
        report['contract_refit']=check_contract(mech,props,fitted) if fitted!=coeffs else report['contract_submitted']
        report['pa_scores']=criteria(report['submitted'],report['refit']);report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=='__main__':fire.Fire(main)
