import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "visual_predictive_processing"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
DURATION_S = 10.0
SEGMENT_S = 10.0
GUARD_S = 2.0
FPS = 8.0
FRAME = 224
N_SETTINGS = 60
N_PANEL = 600
PROTOCOL_VERSION = 2
PROPS_VERSION = 2
NOISE_SEED = 20260327
CARRIER_CONTRAST = 0.25
STIMULUS_CONTRAST = 0.75
SURROUND_GAIN = 0.5
GRATING_CYCLES = 7.0
DRIFT_HZ = 1.0
CONTOUR_KINDS = ("line", "arc", "vee")
CONTOUR_RADIUS = 0.9
VEE_HALF = 0.6
N_NEIGHBOURS = 1
ELEMENT_SPACING = 0.69
BLOB_LONG = 0.135
BLOB_SHORT = 0.0675
DISPLACE = 0.135
MIN_NEIGHBOURS = 2
PATCH_RADIUS = 0.39
ECCENTRICITY = 0.45
POLAR_ANGLES = (90.0, 210.0, 330.0)
FINE_AGREEMENT = (0.0, 0.5, 1.0)
COARSE_AGREEMENT = (0.0, 1.0)
STIMULUS_CONDITIONS = ("both", "surround", "part", "implied")
CONDITIONS = STIMULUS_CONDITIONS + ("base",)
PA_IDS = ["PA1", "PA2", "PA3"]
PA_LABELS = {
    "PA1": "the response to a part of a scene sitting inside its surround",
    "PA2": "how far a location is held back as the surround implies the part",
    "PA3": "which grain of agreement a location answers to",
}
RAW = {"PA1": "response", "PA2": "holding_back", "PA3": "grain_contrast"}


def fingerprint(seed, n_settings=N_SETTINGS):
    payload = json.dumps({
        "n_settings": n_settings, "seed": seed, "duration_s": DURATION_S,
        "segment_s": SEGMENT_S, "guard_s": GUARD_S, "fps": FPS, "frame": FRAME,
        "noise_seed": NOISE_SEED, "carrier_contrast": CARRIER_CONTRAST,
        "stimulus_contrast": STIMULUS_CONTRAST, "grating_cycles": GRATING_CYCLES,
        "drift_hz": DRIFT_HZ, "contour_kinds": CONTOUR_KINDS,
        "contour_radius": CONTOUR_RADIUS, "vee_half": VEE_HALF,
        "n_neighbours": N_NEIGHBOURS, "min_neighbours": MIN_NEIGHBOURS,
        "surround_gain": SURROUND_GAIN, "element_spacing": ELEMENT_SPACING,
        "blob_long": BLOB_LONG, "blob_short": BLOB_SHORT, "displace": DISPLACE,
        "patch_radius": PATCH_RADIUS, "eccentricity": ECCENTRICITY,
        "polar_angles": POLAR_ANGLES, "fine": FINE_AGREEMENT,
        "coarse": COARSE_AGREEMENT, "n_panel": N_PANEL,
        "protocol_version": PROTOCOL_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def test_set_fingerprint(seed, n_settings=N_SETTINGS):
    payload = json.dumps({"recordings": fingerprint(seed, n_settings),
                          "conditions": CONDITIONS, "props_version": PROPS_VERSION},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def usable(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    return pred.shape == truth.shape and bool(np.all(np.isfinite(pred)))


def interaction(activity, props):
    additive = (np.asarray(props["part"], dtype=np.float64)
                + np.asarray(props["surround"], dtype=np.float64)
                - np.asarray(props["baseline"], dtype=np.float64))
    return (np.asarray(activity, dtype=np.float64) - additive).mean(axis=2)


def agreement_design(specs):
    fine = np.array([s["fine"] for s in specs], dtype=np.float64)
    coarse = np.array([s["coarse"] for s in specs], dtype=np.float64)
    return np.stack([np.ones_like(fine), fine, coarse], axis=1)


def slopes(activity, props, specs):
    x = agreement_design(specs)
    y = interaction(activity, props)
    base = np.asarray(props["baseline"], dtype=np.float64)
    drives = np.stack([(np.asarray(props[k], dtype=np.float64) - base).mean(axis=2)
                       for k in ("part", "surround")], axis=2)
    if len(y) <= x.shape[1] + drives.shape[2] or np.linalg.matrix_rank(x) < x.shape[1]:
        return None
    inverse = np.linalg.pinv(x)
    fitted = inverse @ y
    through = np.einsum("kn,npj->kpj", inverse, drives)
    left = y - x @ fitted
    rest = drives - np.einsum("nk,kpj->npj", x, through)
    strength = np.einsum("pij,pj->pi", np.linalg.pinv(np.einsum("npi,npj->pij", rest, rest)),
                         np.einsum("npi,np->pi", rest, left))
    return (fitted[1] - (through[1] * strength).sum(axis=1),
            fitted[2] - (through[2] * strength).sum(axis=1))


def profiles(activity, props, specs):
    out = {}
    pair = slopes(activity, props, specs)
    if pair is None:
        return None
    fine, coarse = pair
    out["holding_back"] = -0.5 * (fine + coarse)
    out["grain_contrast"] = fine - coarse
    return {k: v - v.mean() for k, v in out.items()}


def across_settings(activity):
    activity = np.asarray(activity, dtype=np.float64)
    return activity - activity.mean(axis=0, keepdims=True)


def scored(activity, props, specs):
    got = profiles(activity, props, specs)
    out = {"response": across_settings(activity)}
    out.update({key: None if got is None else got[key]
                for key in ("holding_back", "grain_contrast")})
    return out


def trivial_predictions(props):
    base = np.asarray(props["baseline"], dtype=np.float64)
    part = np.asarray(props["part"], dtype=np.float64)
    surround = np.asarray(props["surround"], dtype=np.float64)
    return {"adding the two": part + surround - base, "copying the surround": surround,
            "copying the part": part}


def skill(pred, truth, references):
    truth = np.asarray(truth, dtype=np.float64)
    floor = min(float(((np.asarray(r, dtype=np.float64) - truth) ** 2).sum())
                for r in references)
    if floor <= 0:
        return None
    return float(1.0 - ((np.asarray(pred, dtype=np.float64) - truth) ** 2).sum() / floor)


def measure(pred, truth, props, specs):
    recorded = profiles(truth, props, specs)
    block = {"holding_back_recorded": (None if recorded is None
                                       else float(np.abs(recorded["holding_back"]).mean())),
             "response_scale": float(np.std(np.asarray(truth, dtype=np.float64)))}
    if not usable(pred, truth) or recorded is None:
        block.update({key: None for key in RAW.values()})
        return block
    predicted = scored(pred, props, specs)
    measured = scored(truth, props, specs)
    copied = [scored(c, props, specs) for c in trivial_predictions(props).values()]
    for key in RAW.values():
        a, b = predicted[key], measured[key]
        if a is None or b is None:
            block[key] = None
            continue
        references = [np.zeros_like(b)] + [c[key] for c in copied if c[key] is not None]
        block[key] = skill(a, b, references)
    return block


def normalized(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def criteria(submitted, refit, target=None):
    out = {}
    for pid, key in RAW.items():
        a = normalized((submitted or {}).get(key))
        b = normalized((refit or {}).get(key))
        out[pid] = round(0.5 * (a + b), 6)
    return out


def score_of(verdicts):
    values = [float(v) for v in verdicts.values()]
    return float(np.mean(values)) if values else 0.0


def subset(props, sel):
    out = dict(props)
    for key in ("surround", "part", "implied", "baseline"):
        out[key] = props[key][sel]
    return out


MECHANISM_INPUTS = ("surround", "part", "implied", "baseline")


def mechanism_props(props,names):
    return {name:props[name] for name in ('t',)+MECHANISM_INPUTS}


def direct_call(label, fn, *args):
    return fn(*args)


def score_mechanism(mech, props, truth, specs, call=direct_call):
    names = [str(name) for name in mech.PROPERTIES]
    shipped = [float(c) for c in mech.COEFFS]
    out = {"shipped_coeffs": shipped}
    try:
        start = time.time()
        pred = call("predict_response", mech.predict_response,
                    mechanism_props(props, names), list(shipped))
        seconds = time.time() - start
        pred = np.asarray(pred, dtype=np.float64)
        out["submitted"] = measure(pred, truth, props, specs)
        out["submitted"]["predict_seconds"] = round(seconds, 2)
        out["submitted"]["prediction_shape"] = list(pred.shape)
        out["submitted"]["prediction_finite"] = bool(np.all(np.isfinite(pred)))
    except Exception:
        raise
    half = len(specs) // 2
    fit_sel, test_sel = np.arange(half), np.arange(half, len(specs))
    try:
        start = time.time()
        refit = [float(c) for c in call("fit_coeffs", mech.fit_coeffs,
                                        mechanism_props(subset(props, fit_sel), names),
                                        truth[fit_sel], list(shipped))]
        fit_seconds = time.time() - start
        out["refit_coeffs"] = refit
        test_props = subset(props, test_sel)
        start = time.time()
        pred = call("predict_response on the other half", mech.predict_response,
                    mechanism_props(test_props, names), list(refit))
        seconds = time.time() - start
        pred = np.asarray(pred, dtype=np.float64)
        out["refit"] = measure(pred, truth[test_sel], test_props,
                               [specs[i] for i in test_sel])
        out["refit"]["fit_seconds"] = round(fit_seconds, 2)
        out["refit"]["predict_seconds"] = round(seconds, 2)
        out["refit"]["prediction_shape"] = list(pred.shape)
        out["refit"]["prediction_finite"] = bool(np.all(np.isfinite(pred)))
    except Exception:
        raise
    out["pa_scores"] = criteria(out["submitted"], out["refit"])
    out["predictive_accuracy"] = round(score_of(out["pa_scores"]), 6)
    return out


def load_test_set():
    d = np.load(TEST_SET_FILE, allow_pickle=False)
    props = {"t": d["t"].astype(np.float64),
             "surround": d["surround"].astype(np.float64),
             "part": d["part"].astype(np.float64),
             "implied": d["implied"].astype(np.float64),
             "baseline": d["baseline"].astype(np.float64)}
    return props, d["truth"].astype(np.float64), json.loads(str(d["specs"])), d["panel"]

protocol = sys.modules[__name__]
from mechanism_sandbox import ContractFailure,SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PROBLEM = protocol.PROBLEM

PREDICT_TIMEOUT=7200.
FIT_TIMEOUT=7200.

def call_with_timeout(fn,timeout,*args):
    return fn(*args)


def read_test_set(seed, n_settings):
    if not (protocol.TEST_SET_FILE.is_file() and protocol.TEST_SET_MANIFEST.is_file()):
        raise RuntimeError(f"no test set at {protocol.TEST_SET_FILE}")
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = protocol.test_set_fingerprint(seed, n_settings)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(
            f"the test set on disk was built for configuration "
            f"{manifest.get('fingerprint')}, this scoring expects {want}. Rebuild it "
            f"and rescore every run scored against the old one.")
    props, truth, specs = protocol.load_test_set()[:3]
    return props, truth, specs, manifest


def bounded_call(label, fn, *args):
    timeout = FIT_TIMEOUT if label.startswith("fit_coeffs") else PREDICT_TIMEOUT
    settings = next((np.asarray(v).shape[0] for k, v in args[0].items() if k != "t"), 0)
    print(f"[eval] {label}: {settings} settings, budget {timeout:.0f}s ...", flush=True)
    start = time.time()
    try:
        out = call_with_timeout(fn, timeout, *args)
    except Exception as exc:
        print(f"[eval] {label}: {type(exc).__name__} after "
              f"{time.time() - start:.1f}s", flush=True)
        raise
    print(f"[eval] {label}: done in {time.time() - start:.1f}s", flush=True)
    return out





def write_report(output, report, started):
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[eval] predictive accuracy: {report.get('predictive_accuracy')}; results: {output}")


def check_contract(mech,props,coeffs):
    base=mech.predict_response(props,coeffs);n,p,_=base.shape
    order=np.arange(n)[::-1]
    if not np.allclose(base,mech.predict_response(subset(props,order),coeffs)[order]) or not np.allclose(base,mech.predict_response(props,coeffs)):raise ContractFailure('setting order or previous requests change prediction')
    panel=np.arange(p)[::-1];relabel={name:(value[:,panel,:] if name!='t' else value) for name,value in props.items()}
    if not np.allclose(base,mech.predict_response(relabel,coeffs)[:,panel,:]):raise ContractFailure('prediction depends on population identity')
    for row in sorted({0,n//2,n-1}):
        if not np.allclose(base[row],mech.predict_response(subset(props,np.array([row])),coeffs)[0]):raise ContractFailure('prediction depends on other scenes')
    for cell in sorted({0,p//2,p-1}):
        single={name:(value[:,cell:cell+1,:] if name!='t' else value) for name,value in props.items()}
        if not np.allclose(base[:,cell],mech.predict_response(single,coeffs)[:,0]):raise ContractFailure('prediction uses another population inputs')
    return {'setting_independent':True,'population_independent':True,'identity_free':True,'fresh_execution':True}


def main(mechanism,output,seed=0,n_settings=protocol.N_SETTINGS,predict_timeout=None,fit_timeout=None):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200));FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time();mech=None;report={'problem':PROBLEM,'seed':int(seed),'status':'complete','submission_valid':False,'pa_scores':{p:0. for p in PA_IDS},'predictive_accuracy':0.,'problems':[]}
    try:
        for name in ('mechanism.py','mechanism.md','experiment.log'):
            if not (Path(mechanism).parent/name).is_file():raise ContractFailure('missing deliverable: '+name)
        image=os.environ.get('EUREKA_AGENT_IMAGE')
        if not image:raise SandboxInfrastructureError('configured agent image unavailable')
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        props,truth,specs,manifest=read_test_set(seed,n_settings)
        report['test_set']={k:manifest.get(k) for k in ('fingerprint','recording_fingerprint','n_settings','n_panel','n_timesteps','pa_ids','scoring')}
        scored=score_mechanism(mech,props,truth,specs,call=bounded_call)
        report.update({k:scored.get(k) for k in ('shipped_coeffs','refit_coeffs','submitted','refit')})
        coeffs=list(mech.COEFFS);fitted=list(mech.fitted_coeffs)
        report['contract_submitted']=check_contract(mech,props,coeffs);report['contract_refit']=check_contract(mech,props,fitted) if fitted!=coeffs else report['contract_submitted']
        report['pa_scores']=scored['pa_scores'];report['predictive_accuracy']=scored['predictive_accuracy'];report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=='__main__':fire.Fire(main)
