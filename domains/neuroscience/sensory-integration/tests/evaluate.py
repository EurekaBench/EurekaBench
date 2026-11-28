import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "sensory_integration"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
N_SETTINGS = 100
DURATION_S = 100.0
SEGMENT_S = 10.0
GUARD_S = 2.0
SETTINGS_PER_CLIP = int(DURATION_S // SEGMENT_S)
FPS = 8.0
FRAME = 224
SAMPLE_RATE = 16000
NOISE_SEED = 20240304
EVENT_PERIOD_S = 2.0
EVENT_ONSET_S = 1.0
VISUAL_EVENT_S = 0.9
SPEECH_MAX_S = 0.9
CLASS_WORDS = ("hammer", "violin")
CLASS_RGB = ((1.0, 0.30, 0.12), (0.12, 0.38, 1.0))
WORD_FONT_PX = 46
WORD_JITTER_PX = 14
CARRIER_CONTRAST = 0.45
CARRIER_REFRESH_HZ = 4.0
CARRIER_AUDIO_LEVEL = 0.25
EVENT_AUDIO_LEVEL = 0.7
INFORMATIVENESS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TRANSCRIBE = True
N_PANEL = 800
PROTOCOL_VERSION = 2
PA_IDS = [f"PA{i}" for i in range(1, 5)]
PA_LABELS = {
    "PA1": "how much of the two senses together reaches a location",
    "PA2": "which of the two senses a location favours",
    "PA3": "how much of a location's no-stimulus level survives",
    "PA4": "which locations carry the part neither sense accounts for",
}
RIDGE = 1e-9


def fingerprint(seed):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "seed": seed, "duration_s": DURATION_S,
        "segment_s": SEGMENT_S, "guard_s": GUARD_S,
        "settings_per_clip": SETTINGS_PER_CLIP,
        "fps": FPS, "frame": FRAME, "sample_rate": SAMPLE_RATE,
        "noise_seed": NOISE_SEED, "event_period_s": EVENT_PERIOD_S,
        "event_onset_s": EVENT_ONSET_S, "visual_event_s": VISUAL_EVENT_S,
        "speech_max_s": SPEECH_MAX_S, "words": CLASS_WORDS,
        "word_font_px": WORD_FONT_PX, "word_jitter_px": WORD_JITTER_PX,
        "class_rgb": CLASS_RGB,
        "carrier_contrast": CARRIER_CONTRAST, "carrier_refresh_hz": CARRIER_REFRESH_HZ,
        "carrier_audio_level": CARRIER_AUDIO_LEVEL, "transcribe": TRANSCRIBE,
        "event_audio_level": EVENT_AUDIO_LEVEL, "informativeness": INFORMATIVENESS,
        "n_panel": N_PANEL, "protocol_version": PROTOCOL_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def usable(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    return pred.shape == truth.shape and bool(np.all(np.isfinite(pred)))


def response_design(props):
    base = np.asarray(props["baseline"], dtype=np.float64)
    a = np.asarray(props["auditory"], dtype=np.float64) - base
    v = np.asarray(props["visual"], dtype=np.float64) - base
    columns = [a, v, base, np.ones_like(base)]
    flat = [c.transpose(1, 0, 2).reshape(base.shape[1], -1) for c in columns]
    return a, v, base, np.stack(flat, axis=-1)


def location_solver(x):
    gram = np.einsum("pmk,pml->pkl", x, x) + RIDGE * np.eye(x.shape[-1])[None]
    inverse = np.linalg.inv(gram)

    def apply(y):
        flat = np.asarray(y, dtype=np.float64).transpose(1, 0, 2)
        flat = flat.reshape(x.shape[0], -1)
        weights = np.einsum("pkl,pml,pm->pk", inverse, x, flat)
        return weights, flat - np.einsum("pmk,pk->pm", x, weights)
    return apply


def location_profiles(weights, remainder):
    raw = {"pass_through": 0.5 * (weights[:, 0] + weights[:, 1]),
           "sense_balance": weights[:, 0] - weights[:, 1],
           "baseline_retention": weights[:, 2],
           "extra_size": remainder.std(axis=1)}
    return {key: value - value.mean() for key, value in raw.items()}


def location_statistics(a, v, base):
    axes = (0, 2)
    abs_a, abs_v = np.abs(a), np.abs(v)
    mean_a, mean_v = abs_a.mean(axis=axes), abs_v.mean(axis=axes)
    columns = [mean_a, mean_v, a.std(axis=axes), v.std(axis=axes),
               base.std(axis=axes), base.mean(axis=axes),
               (abs_a * abs_v).mean(axis=axes),
               np.minimum(abs_a, abs_v).mean(axis=axes),
               mean_a / (mean_a + mean_v + 1e-9)]
    return np.stack(columns + [np.ones(len(mean_a))], axis=1)


def r_squared(pred, truth):
    var = float(np.var(truth))
    if var <= 0 or len(np.atleast_1d(truth)) < 2:
        return None
    return float(1.0 - np.mean((pred - truth) ** 2) / var)


RAW = {"PA1": "pass_through", "PA2": "sense_balance",
       "PA3": "baseline_retention", "PA4": "extra_size"}


def measure(pred, truth, props, specs, baselines=None):
    a, v, base, x = response_design(props)
    solve = location_solver(x)
    weights_true, remainder_true = solve(truth)
    recorded = location_profiles(weights_true, remainder_true)
    block = {"pass_through_recorded": float(0.5 * (weights_true[:, 0]
                                                   + weights_true[:, 1]).mean()),
             "sense_balance_recorded": float((weights_true[:, 0]
                                              - weights_true[:, 1]).mean()),
             "baseline_retention_recorded": float(weights_true[:, 2].mean()),
             "extra_size_recorded": float(remainder_true.std())}
    if not usable(pred, truth):
        block.update({key: None for key in RAW.values()})
        return block
    weights, remainder = solve(np.asarray(pred, dtype=np.float64))
    predicted = location_profiles(weights, remainder)
    for key in RAW.values():
        block[key] = r_squared(predicted[key], recorded[key])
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
    for key in ("auditory", "visual", "baseline"):
        out[key] = props[key][sel]
    return out


def target(props, truth, specs):
    a, v, base, x = response_design(props)
    weights, remainder = location_solver(x)(truth)
    stats = location_statistics(a, v, base)
    block = {}
    for key, value in location_profiles(weights, remainder).items():
        fitted, *_ = np.linalg.lstsq(stats, value, rcond=None)
        block[key] = r_squared(stats @ fitted, value)
    block["n_terms"] = int(stats.shape[1])
    return block


def load_test_set():
    d = np.load(TEST_SET_FILE, allow_pickle=False)
    specs = json.loads(str(d["specs"]))
    props = {"t": d["t"].astype(np.float64),
             "auditory": d["auditory"].astype(np.float64),
             "visual": d["visual"].astype(np.float64),
             "baseline": d["baseline"].astype(np.float64)}
    return props, d["truth"].astype(np.float64), specs, d["panel"]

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
    props, truth, specs = protocol.load_test_set()[:3]
    return props, truth, specs, manifest


def timed(label, fn, timeout, *args):
    settings = (np.asarray(args[0]["visual"]).shape[0]
                if args and isinstance(args[0], dict) else 0)
    print(f"[eval] {label}: {settings} settings, budget {timeout:.0f}s ...", flush=True)
    start = time.time()
    try:
        out = call_with_timeout(fn, timeout, *args)
    except Exception as exc:
        print(f"[eval] {label}: {type(exc).__name__} after {time.time() - start:.1f}s",
              flush=True)
        raise
    print(f"[eval] {label}: done in {time.time() - start:.1f}s", flush=True)
    return out


def score_block(mech, coeffs, props, truth, specs, label):
    start = time.time()
    pred = np.asarray(timed(label, mech.predict_response, PREDICT_TIMEOUT,
                            props, list(coeffs)), dtype=np.float64)
    seconds = time.time() - start
    block = protocol.measure(pred, truth, props, specs)
    block["predict_seconds"] = round(seconds, 2)
    block["n_coeffs"] = len(coeffs)
    return block


def score_refit(mech, coeffs, props, truth, specs):
    half = len(specs) // 2
    fit_sel, test_sel = np.arange(half), np.arange(half, len(specs))
    start = time.time()
    refit = [float(c) for c in timed(
        "fit_coeffs (refit half)", mech.fit_coeffs, FIT_TIMEOUT,
        protocol.subset(props, fit_sel), truth[fit_sel], list(coeffs))]
    seconds = time.time() - start
    block = score_block(mech, refit, protocol.subset(props, test_sel), truth[test_sel],
                        [specs[i] for i in test_sel], "predict_response (refit)")
    block["fit_seconds"] = round(seconds, 2)
    block["refit_coeffs"] = [round(c, 8) for c in refit]
    return block


def target_from(manifest, props, truth, specs):
    top = (manifest or {}).get("target") or {}
    if all(top.get(key) is not None for key in protocol.RAW.values()):
        return top, False
    print("[eval] the target in the manifest predates these criteria; remeasuring it "
          "from the recordings", flush=True)
    return protocol.target(props, truth, specs), True


def data_context(manifest):
    return {"target": (manifest or {}).get("target"),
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
    base=mech.predict_response(props,coeffs);n,p,_=base.shape
    order=np.arange(n)[::-1];reverse=subset(props,order)
    if not np.allclose(base,mech.predict_response(reverse,coeffs)[order]) or not np.allclose(base,mech.predict_response(props,coeffs)):raise ContractFailure('setting order or previous requests change prediction')
    panel=np.arange(p)[::-1];relabel={name:(value[:,panel,:] if name!='t' else value) for name,value in props.items()}
    if not np.allclose(base,mech.predict_response(relabel,coeffs)[:,panel,:]):raise ContractFailure('prediction depends on cortical location identity')
    for row in sorted({0,n//2,n-1}):
        single=subset(props,np.array([row]))
        if not np.allclose(base[row],mech.predict_response(single,coeffs)[0]):raise ContractFailure('prediction depends on other settings')
    return {'setting_independent':True,'location_identity_free':True,'fresh_execution':True}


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
        props,truth,specs,manifest=read_test_set(seed);report['test_set']=manifest;report['data_context']=data_context(manifest)
        top,remeasured=target_from(manifest,props,truth,specs);report['data_context']['target']=top;report['data_context']['target_remeasured']=remeasured
        if not top:raise SandboxInfrastructureError('test-data normalization target is missing')
        coeffs=list(mech.COEFFS);report['submitted']=score_block(mech,coeffs,props,truth,specs,'predict_response');report['refit']=score_refit(mech,coeffs,props,truth,specs)
        report['contract_submitted']=check_contract(mech,props,coeffs);fitted=list(mech.fitted_coeffs)
        report['contract_refit']=check_contract(mech,props,fitted) if fitted!=coeffs else report['contract_submitted']
        report['pa_scores']=criteria(report['submitted'],report['refit'],top);report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__=='__main__':fire.Fire(main)
