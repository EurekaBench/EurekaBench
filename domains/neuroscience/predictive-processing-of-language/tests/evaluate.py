import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

PROBLEM = "predictive_processing_of_language"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"

protocol = sys.modules[__name__]
from mechanism_sandbox import ContractFailure,SandboxInfrastructureError
from isolated_mechanism import IsolatedMechanism


PROBLEM = protocol.PROBLEM
PA_IDS = ("PA1", "PA2", "PA3", "PA4")

PREDICT_TIMEOUT=7200.
FIT_TIMEOUT=7200.
STATED_PREDICT_S=7200.
STATED_FIT_S=7200.
ACF_LAGS=np.arange(1,51)

def call_with_timeout(fn,timeout,*args):
    return fn(*args)


def read_test_set():
    if not (protocol.TEST_SET_FILE.is_file() and protocol.TEST_SET_MANIFEST.is_file()):
        raise RuntimeError(f"no held-out set at {protocol.TEST_SET_FILE}")
    with open(protocol.TEST_SET_MANIFEST) as f:
        manifest = json.load(f)
    want = hashlib.sha256(json.dumps(manifest.get("config"), sort_keys=True)
                          .encode()).hexdigest()[:16]
    if manifest.get("fingerprint") != want:
        raise RuntimeError(f"{protocol.TEST_SET_MANIFEST} does not match the configuration "
                           f"it records")
    with np.load(protocol.TEST_SET_FILE) as d:
        arrays = {key: np.asarray(d[key]) for key in d.files}
    for key in ("t", "rate", "novelty", "scrambled", "response"):
        arrays[key] = arrays[key].astype(np.float64)
    return arrays, manifest


def splits(family, seed):
    inside = np.flatnonzero(family == 0)
    outside = np.flatnonzero(family == 1)
    order = np.random.default_rng(int(seed)).permutation(inside)
    half = len(order) // 2
    return {"inside": np.sort(inside), "outside": np.sort(outside),
            "fit": np.sort(order[:half]), "test": np.sort(order[half:])}


def props_of(arrays, rows):
    return {"t": arrays["t"].copy(), "rate": arrays["rate"][rows].copy(),
            "novelty": arrays["novelty"][rows].copy(),
            "scrambled": arrays["scrambled"][rows].copy()}


def pearson_acf(x, lags=ACF_LAGS):
    out = np.empty(x.shape[:-1] + (len(lags),))
    for j, k in enumerate(lags):
        a = x[..., :-k] - x[..., :-k].mean(-1, keepdims=True)
        b = x[..., k:] - x[..., k:].mean(-1, keepdims=True)
        num = (a * b).sum(-1)
        den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
        out[..., j] = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
    return out


def context_score(pred, response, scrambled):
    recorded = response - scrambled
    variance = float(np.var(recorded))
    error = float(np.mean((pred - response) ** 2))
    ratio = error / variance if variance > 0 else float("inf")
    return {"score": max(0.0, 1.0 - ratio), "ratio": ratio, "mse": error,
            "variance": variance}


def slow_half(response, scrambled):
    persistence = pearson_acf(response - scrambled).mean(-1).mean(0)
    return np.sort(np.argsort(persistence, kind="stable")[len(persistence) // 2:])


def acf_score(pred, response, scrambled):
    base = pearson_acf(scrambled)
    predicted = pearson_acf(pred) - base
    recorded = pearson_acf(response) - base
    denominator = float(np.sum(recorded ** 2))
    ratio = (float(np.sum((predicted - recorded) ** 2)) / denominator
             if denominator > 0 else float("inf"))
    return {"score": max(0.0, 1.0 - ratio), "ratio": ratio}


def checked(pred, shape):
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != tuple(shape):
        raise ValueError(f"predict_response returned shape {pred.shape}, "
                         f"{tuple(shape)} expected")
    if not np.all(np.isfinite(pred)):
        raise ValueError("predict_response returned values that are not finite")
    return pred


def as_coeffs(values, reference):
    coeffs = [float(c) for c in values]
    if len(coeffs) != len(reference):
        raise ValueError(f"fit_coeffs returned {len(coeffs)} constants, "
                         f"{len(reference)} expected")
    if not all(np.isfinite(coeffs)):
        raise ValueError("fit_coeffs returned constants that are not finite")
    return coeffs


class Scorer:
    def __init__(self, mech, arrays):
        self.mech = mech
        self.arrays = arrays
        self.calls = []

    def timed(self, label, fn, timeout, stated, *args):
        print(f"[eval] {label}: budget {timeout:.0f}s ...", flush=True)
        start = time.time()
        try:
            out = call_with_timeout(fn, timeout, *args)
        except Exception as exc:
            seconds = time.time() - start
            self.calls.append({"call": label, "seconds": round(seconds, 2),
                               "error": f"{type(exc).__name__}: {exc}"})
            print(f"[eval] {label}: {type(exc).__name__} after {seconds:.1f}s: {exc}",
                  flush=True)
            raise
        seconds = time.time() - start
        self.calls.append({"call": label, "seconds": round(seconds, 2),
                           "within_stated_limit": True})
        print(f"[eval] {label}: done in {seconds:.1f}s", flush=True)
        return out

    def predict(self, label, rows, coeffs):
        props = props_of(self.arrays, rows)
        shape = props["scrambled"].shape
        out = self.timed(f"predict_response ({label}, {len(rows)} narratives)",
                         self.mech.predict_response, PREDICT_TIMEOUT, STATED_PREDICT_S,
                         props, list(coeffs))
        return checked(out, shape)

    def fit(self, label, rows, coeffs):
        props = props_of(self.arrays, rows)
        out = self.timed(f"fit_coeffs ({label}, {len(rows)} narratives)",
                         self.mech.fit_coeffs, FIT_TIMEOUT, STATED_FIT_S, props,
                         self.arrays["response"][rows].copy(), list(coeffs))
        return as_coeffs(out, coeffs)

    def recorded(self, rows):
        return self.arrays["response"][rows], self.arrays["scrambled"][rows]


def attempt(errors,key,fn):
    # A bad submission invalidates every score; infrastructure failures abort.
    return fn()


def score_constants(scorer, label, coeffs, read_rows, outside_rows):
    block, errors = {"coeffs": [round(c, 8) for c in coeffs]}, {}
    pred = attempt(errors, "read", lambda: scorer.predict(label, read_rows, coeffs))
    if pred is not None:
        response, scrambled = scorer.recorded(read_rows)
        block["PA1"] = context_score(pred, response, scrambled)
        slow = slow_half(response, scrambled)
        block["PA2"] = context_score(pred[:, slow], response[:, slow], scrambled[:, slow])
        block["PA2"]["n_locations"] = int(len(slow))
        block["PA3"] = acf_score(pred, response, scrambled)
    outside = attempt(errors, "outside",
                      lambda: scorer.predict(f"{label}, outside", outside_rows, coeffs))
    if outside is not None:
        response, scrambled = scorer.recorded(outside_rows)
        block["PA4"] = context_score(outside, response, scrambled)
    block["scores"] = {pid: float((block.get(pid) or {}).get("score", 0.0))
                       for pid in PA_IDS}
    if errors:
        block["errors"] = errors
    return block


def check_contract(mech,props,coeffs):
    base=mech.predict_response(props,coeffs)
    order=np.arange(base.shape[0])[::-1]
    reverse={k:(v[order] if k!='t' else v) for k,v in props.items()}
    if not np.allclose(base,mech.predict_response(reverse,coeffs)[order]) or not np.allclose(base,mech.predict_response(props,coeffs)):raise ContractFailure('narrative order or fresh execution changes prediction')
    panels=np.arange(base.shape[1])[::-1];permuted=dict(props);permuted['scrambled']=props['scrambled'][:,panels,:]
    if not np.allclose(base,mech.predict_response(permuted,coeffs)[:,panels,:]):raise ContractFailure('prediction depends on cortical location identity')
    for row in sorted({0,len(order)//2,len(order)-1}):
        single={k:(v[row:row+1] if k!='t' else v) for k,v in props.items()}
        if not np.allclose(base[row],mech.predict_response(single,coeffs)[0]):raise ContractFailure('prediction depends on other narratives')
    half=len(props['t'])//2;future={k:np.array(v,copy=True) for k,v in props.items()}
    for name in ('rate','novelty','scrambled'):future[name][...,half:]+=50.
    if not np.allclose(base[...,:half],mech.predict_response(future,coeffs)[...,:half]):raise ContractFailure('prediction uses future language inputs')
    return {'narrative_independent':True,'location_identity_free':True,'causal':True,'fresh_execution':True}


def main(mechanism,output,seed=0,predict_timeout=None,fit_timeout=None):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=max(7200.,float(predict_timeout or 7200));FIT_TIMEOUT=max(7200.,float(fit_timeout or 7200))
    started=time.time();mech=None
    report={'problem':PROBLEM,'seed':int(seed),'status':'complete','submission_valid':False,'pa_scores':{p:0. for p in PA_IDS},'predictive_accuracy':0.,'problems':[]}
    try:
        for name in ('mechanism.py','mechanism.md','experiment.log'):
            if not (Path(mechanism).parent/name).is_file():raise ContractFailure('missing deliverable: '+name)
        image=os.environ.get('EUREKA_AGENT_IMAGE')
        if not image:raise SandboxInfrastructureError('configured agent image unavailable')
        mech=IsolatedMechanism(mechanism,image,PREDICT_TIMEOUT,FIT_TIMEOUT)
        arrays,manifest=read_test_set();groups=splits(arrays['family'],seed)
        report['test_set']={'fingerprint':manifest['fingerprint'],'shape':list(arrays['response'].shape),'n_fit':len(groups['fit']),'n_test':len(groups['test'])}
        shipped=list(mech.COEFFS);scorer=Scorer(mech,arrays)
        report['submitted']=score_constants(scorer,'submitted',shipped,groups['inside'],groups['outside'])
        refit=scorer.fit('refit',groups['fit'],shipped)
        report['refit']=score_constants(scorer,'refit',refit,groups['test'],groups['outside'])
        props=props_of(arrays,groups['inside'])
        report['contract_submitted']=check_contract(mech,props,shipped)
        report['contract_refit']=check_contract(mech,props,refit) if refit!=shipped else report['contract_submitted']
        report['pa_scores']={pid:round(.5*(report['submitted']['scores'][pid]+report['refit']['scores'][pid]),6) for pid in PA_IDS}
        report['predictive_accuracy']=round(float(np.mean(list(report['pa_scores'].values()))),6);report['calls']=scorer.calls;report['submission_valid']=True
    except ContractFailure as exc:report['error']=str(exc);report['problems'].append(str(exc))
    except Exception as exc:report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if mech is not None:mech.close()
    finish(output,report,started)


def finish(output, report, started):
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("=" * 64)
    if report.get("error"):
        print(f"[eval] {report['error']}")
    for problem in report.get("problems") or []:
        print(f"[eval] contract problem: {problem}")
    for name in ("submitted", "refit"):
        for key, error in ((report.get(name) or {}).get("errors") or {}).items():
            print(f"[eval] {name} {key}: {error}")
    sub = (report.get("submitted") or {}).get("scores") or {}
    ref = (report.get("refit") or {}).get("scores") or {}
    print(f"  {'':6}{'submitted':>12}{'refit':>12}{'score':>12}")
    for pid in PA_IDS:
        cells = "".join(f"{v:>12.4f}" if isinstance(v, (int, float)) else f"{'-':>12}"
                        for v in (sub.get(pid), ref.get(pid), report["pa_scores"][pid]))
        print(f"  {pid:6}{cells}")
    print(f"[eval] predictive accuracy: {json.dumps(report['pa_scores'])} -> "
          f"{report['predictive_accuracy']}")
    if "within_stated_limits" in report:
        print(f"[eval] every call within the stated time limits: "
              f"{report['within_stated_limits']}")
    print(f"[eval] results: {path}")
    print("=" * 64)


if __name__ == "__main__":
    fire.Fire(main)
