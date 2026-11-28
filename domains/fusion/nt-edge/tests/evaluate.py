import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import fire
import numpy as np

import protocol as coupled

PROBLEM = "nt_edge"

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_SET_DIR = PACKAGE_ROOT / "test_set"
TEST_SET_FILE = TEST_SET_DIR / "heldout.npz"
TEST_SET_MANIFEST = TEST_SET_DIR / "manifest.json"
PROTOCOL_VERSION = 3
REFERENCE = dict(R0=1.67, Z0=0.0, a=0.56, kappa=1.6, delta=-0.5, delta_lower=-0.5,
                 kappa_lower=1.6, machine_scale=1.0, Ip=0.9e6, B0=2.0, n_e_ped=3.0e19,
                 P_heat=6.0e6, Z_eff=2.0, impurity="C", T_sep=100.0)
UNSEEN_SCALE = 1.5
AXES = {"Ip": (0.6e6, 1.2e6), "B0": (1.6, 2.2), "n_e_ped": (2.2e19, 3.6e19),
        "P_heat": (3.0e6, 12.0e6), "Z_eff": (1.6, 2.4), "kappa": (1.45, 1.6),
        "delta_abs": (0.3, 0.55)}
TRIANGULARITY_STEPS = (-0.55, -0.33, -0.11, 0.11, 0.33, 0.55)
POWER_STEPS = {"reversed": (1.5e6, 3.0e6, 6.0e6, 11.0e6, 18.0e6),
               "dshape": (0.3e6, 0.6e6, 1.5e6, 4.0e6, 9.0e6)}
DENSITY_STEPS = (2.0e19, 2.6e19, 3.2e19, 3.8e19)
RADIATION_STEPS = (1.6, 2.2, 2.8)
UNSEEN_POWERS = (6.0e6, 10.0e6, 16.0e6, 24.0e6)
FAMILIES = {"mirrored_pair": 12, "half_pair": 8, "triangularity_scan": 4, "power_scan": 6,
            "density_scan": 3, "radiation_scan": 2, "unseen_machine": 8}
PA_IDS = [f"PA{i}" for i in range(1, 9)]
PA_MEASURES = (("PA1", "barrier_pairs"), ("PA2", "barrier_triangularity"),
               ("PA3", "barrier_scans"), ("PA4", "alpha_edge_r2"), ("PA5", "log_lambda_q_r2"),
               ("PA6", "log_q_peak_r2"), ("PA7", "tau_imp_r2"), ("PA8", "barrier_unseen"))
TRUTH_KEYS = ("barrier", "alpha_edge", "lambda_q", "q_peak", "tau_imp")
PROPS_PROFILE = ("rho", "theta", "R", "Z", "B", "B_pol", "q", "psi", "volume", "vpr", "area",
                 "grad_rho", "grad_rho_sq", "n_e", "R_grid", "Z_grid", "psi_rz", "psi_n_grid",
                 "F", "boundary", "limiter")
PROPS_SCALAR = ("psi_axis", "psi_lcfs", "R_axis", "Z_axis", "P_heat", "P_rad", "B_0", "Ip",
                "Z_eff", "Z_imp", "A_i", "T_sep")
PROPS_KEYS = PROPS_PROFILE + PROPS_SCALAR


def fingerprint(seed):
    payload = json.dumps({"seed": seed, "reference": REFERENCE, "axes": AXES,
                          "triangularity": TRIANGULARITY_STEPS, "power": POWER_STEPS,
                          "density": DENSITY_STEPS, "radiation": RADIATION_STEPS,
                          "unseen": [UNSEEN_SCALE, UNSEEN_POWERS], "families": FAMILIES,
                          "closure": coupled.CLOSURE, "torax": coupled.TORAX,
                          "gpec": gpec_numerics(), "version": PROTOCOL_VERSION,
                          "props": list(PROPS_KEYS)},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


GPEC = dict(n_scan=32, mpsi=48, mtheta=256, max_alpha_scale=8.0)


def gpec_numerics():
    return dict(GPEC)


def pooled_r2(pred, truth):
    pred, truth = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(truth)
    if ok.sum() < 3:
        return None
    residual = np.sum((pred[ok] - truth[ok]) ** 2)
    total = np.sum((truth[ok] - truth[ok].mean()) ** 2)
    return float(1.0 - residual / total) if total > 0 else None


def balanced_accuracy(pred, truth):
    pred = np.asarray(pred, dtype=float) > 0.5
    truth = np.asarray(truth, dtype=float) > 0.5
    if truth.all() or (~truth).all():
        return None
    tpr = float(np.mean(pred[truth]))
    tnr = float(np.mean(~pred[~truth]))
    return 0.5 * (tpr + tnr)


def rows_of(specs, families):
    return [s["index"] for s in specs if s["family"] in families]


def regime_r2(pred, truth, barrier):
    scores = []
    for regime in (0.0, 1.0):
        rows = np.flatnonzero(np.asarray(barrier) == regime)
        if rows.size >= 3:
            score = pooled_r2(np.asarray(pred)[rows], np.asarray(truth)[rows])
            if score is not None:
                scores.append(score)
    return float(np.mean(scores)) if scores else None


def measure(pred, truth, specs):
    pairs = rows_of(specs, ("mirrored_pair", "half_pair"))
    delta = rows_of(specs, ("triangularity_scan",))
    scans = rows_of(specs, ("power_scan", "density_scan", "radiation_scan"))
    unseen = rows_of(specs, ("unseen_machine",))
    pb, tb = np.asarray(pred["barrier"]), np.asarray(truth["barrier"])
    log = lambda v: np.log(np.clip(np.asarray(v, dtype=float), 1e-9, None))
    return {
        "barrier_pairs": balanced_accuracy(pb[pairs], tb[pairs]) if pairs else None,
        "barrier_triangularity": balanced_accuracy(pb[delta], tb[delta]) if delta else None,
        "barrier_scans": balanced_accuracy(pb[scans], tb[scans]) if scans else None,
        "alpha_edge_r2": regime_r2(pred["alpha_edge"], truth["alpha_edge"], tb),
        "log_lambda_q_r2": pooled_r2(log(pred["lambda_q"]), log(truth["lambda_q"])),
        "log_q_peak_r2": pooled_r2(log(pred["q_peak"]), log(truth["q_peak"])),
        "tau_imp_r2": regime_r2(pred["tau_imp"], truth["tau_imp"], tb),
        "barrier_unseen": balanced_accuracy(pb[unseen], tb[unseen]) if unseen else None,
        "n_settings": int(tb.size),
    }


def normalized(pid, value):
    if value is None or not np.isfinite(value):
        return 0.0
    if pid in ("PA1", "PA2", "PA3", "PA8"):
        return float(min(1.0, max(0.0, 2.0 * float(value) - 1.0)))
    return float(min(1.0, max(0.0, float(value))))


def pa_scores(block):
    return {pid: round(normalized(pid, (block or {}).get(key)), 4) for pid, key in PA_MEASURES}


def fit_split(specs):
    fit = []
    for s in specs:
        if s["family"] == "mirrored_pair":
            fit.append(s["pair_index"] % 2 == 0)
        elif s["family"] == "triangularity_scan":
            fit.append(s["scan_index"] % 2 == 0)
        elif s["family"] == "power_scan":
            fit.append(s["scan_index"] in (0, 4))
        else:
            fit.append(False)
    fit = np.asarray(fit, dtype=bool)
    return fit, ~fit


def subset(props, truth, specs, sel):
    rows = np.flatnonzero(np.asarray(sel))
    picked = [dict(specs[row], index=position, setting_index=specs[row]["index"])
              for position, row in enumerate(rows)]
    return ([props[row] for row in rows],
            {key: np.asarray(value)[rows] for key, value in truth.items()}, picked)


def load_test_set(out_dir=None):
    out = Path(out_dir) if out_dir else TEST_SET_DIR
    with open(out / TEST_SET_MANIFEST.name) as handle:
        manifest = json.load(handle)
    archive = np.load(out / TEST_SET_FILE.name)
    n = manifest["n_settings"]
    props = [{} for _ in range(n)]
    truth = {}
    for key in archive.files:
        parts = key.split("|")
        if parts[0] == "props":
            value = archive[key]
            props[int(parts[1])][parts[2]] = float(value) if value.ndim == 0 else value
        else:
            truth[parts[1]] = archive[key]
    return manifest, props, truth






REQUIRED_MEMBERS = ("PROPERTIES", "COEFFS", "predict", "fit_coeffs")
MAX_COEFFS = 12
ALLOWED_IMPORTS = ("numpy", "scipy")
STATED_PREDICT_S = 7200.0
STATED_FIT_S = 7200.0
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0
IMPORT_TIMEOUT = 7200.0
HEARTBEAT = 15.0
QUANTITIES = TRUTH_KEYS





def timed(label,n,fn,timeout,*args):
    if not isinstance(getattr(fn,"__self__",None),Mechanism):raise ValueError("only isolated data-proxy methods may be invoked")
    return fn(*args)








def _trusted_module(name):
    if name not in ("mechanism_contract", "mechanism_sandbox"):
        raise ValueError("unknown trusted evaluator component")
    spec = importlib.util.spec_from_file_location("nt_edge_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def bounded_timeout(value, default):
    value = default if value is None else float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("evaluation timeout must be positive and finite")
    return max(7200.0, value)

def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:json_value(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [json_value(v) for v in value]
    return value

def load_mechanism(path, sandbox):
    import tempfile
    try:
        source=_sandbox._read_regular(Path(path),_contract.MAX_SOURCE_BYTES)
        metadata=validate_source(source.decode("utf-8"))
    except (OSError,ValueError,UnicodeError) as error:
        raise ContractFailure(f"invalid mechanism.py: {error}") from error
    snapshot=tempfile.TemporaryDirectory(prefix="nt-edge-submission-")
    frozen=Path(snapshot.name)/"mechanism.py"
    try:
        frozen.write_bytes(source);frozen.chmod(0o400)
        observed=sandbox.invoke(frozen,{"operation":"validate"},IMPORT_TIMEOUT)
        if observed!=metadata:raise ContractFailure("initialization changed literal declarations")
        return Mechanism(frozen,metadata,sandbox,snapshot)
    except BaseException:
        snapshot.cleanup()
        raise

def submission_errors(folder):
    """Reject missing files, symlinks, special files and oversized artifacts."""
    import stat
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        return ["submission must be a real directory"]
    failures, total = [], 0
    for name in ("mechanism.md", "mechanism.py", "experiment.log"):
        path = folder / name
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
                failures.append(f"missing, empty or unsafe {name}")
        except OSError:
            failures.append(f"missing or unreadable {name}")
    for path in folder.rglob("*"):
        try:
            info = path.lstat()
        except OSError:
            failures.append("submission changed or contains an unreadable path")
            continue
        if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            failures.append("submission contains symbolic links or special files")
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
            if info.st_nlink != 1:
                failures.append("submission contains multiply linked files")
    if total > 1024 ** 3:
        failures.append("submission exceeds 1 GiB")
    return sorted(set(failures))

def project_properties(props, paths):
    return [{key:json_value(prop[key]) for key in paths if key in prop} for prop in props]

class Mechanism:
    """A trusted data-only handle; source executes only in fresh OS sandboxes."""
    def __init__(self,path,metadata,sandbox,snapshot=None):
        self.path,self.sandbox,self.snapshot=Path(path),sandbox,snapshot
        self.PROPERTIES=tuple(metadata["properties"]);self.COEFFS=tuple(metadata["coeffs"])
    def close(self):
        if self.snapshot is not None:self.snapshot.cleanup();self.snapshot=None
    def invoke(self,operation,props,coeffs,targets=None):
        request={"operation":operation,"props":project_properties(props,self.PROPERTIES),"coeffs":json_value(coeffs)}
        if operation=="fit":request["targets"]=json_value(targets)
        return self.sandbox.invoke(self.path,request,FIT_TIMEOUT if operation=="fit" else PREDICT_TIMEOUT)
    def predict(self,props,coeffs):return self.invoke("predict",props,coeffs)
    def fit_coeffs(self,props,targets,coeffs_init):
        first=self.invoke("fit",props,coeffs_init,targets);second=self.invoke("fit",props,coeffs_init,targets)
        if (not isinstance(first,list) or len(first)!=len(self.COEFFS) or len(first)>MAX_COEFFS
                or any(type(x) not in (int,float) or not np.isfinite(x) for x in first)):
            raise ContractFailure("fit_coeffs must return the same finite coefficient count")
        if not np.array_equal(first,second):raise ContractFailure("fit_coeffs changes across fresh identical calls")
        return [float(x) for x in first]

_contract=_trusted_module("mechanism_contract")
_sandbox=_trusted_module("mechanism_sandbox")
validate_source=_contract.validate_source
Sandbox,ContractFailure=_sandbox.Sandbox,_sandbox.ContractFailure
SandboxInfrastructureError=_sandbox.SandboxInfrastructureError


def read_test_set(seed):
    if not (TEST_SET_FILE.is_file() and TEST_SET_MANIFEST.is_file()):
        raise RuntimeError(f"no test set at {TEST_SET_FILE}")
    manifest, props, truth = load_test_set()
    want = fingerprint(seed)
    if manifest.get("fingerprint") != want:
        raise RuntimeError(
            f"the test set on disk was built for configuration "
            f"{manifest.get('fingerprint')}, this scoring expects {want}. Rebuild it "
            f"and rescore every run scored against the old one.")
    if list(manifest.get("props_keys", [])) != list(PROPS_KEYS):
        raise RuntimeError("the test set on disk carries other props entries than the task states now")
    return manifest, props, truth, manifest["specs"]


def truth_dict(truth):
    return {key: np.asarray(truth[key], dtype=np.float64) for key in QUANTITIES}











def predict(mech, props, coeffs, label="predict"):
    start = time.time()
    raw = timed(label, len(props), mech.predict, PREDICT_TIMEOUT,
                props, list(coeffs))
    if not isinstance(raw, dict):
        raise ContractFailure(f"predict returned {type(raw).__name__}, the task states a dict")
    missing = [key for key in QUANTITIES if key not in raw]
    if missing:
        raise ContractFailure(f"predict returned no {missing}")
    pred = {}
    for key in QUANTITIES:
        values = np.asarray(raw[key], dtype=np.float64).reshape(-1)
        if values.shape != (len(props),):
            raise ContractFailure(f"predict returned shape {values.shape} for {key}, the task "
                               f"states ({len(props)},)")
        if not np.all(np.isfinite(values)):
            raise ContractFailure(f"predict returned a non-finite value for {key}")
        pred[key] = values
    return pred, time.time() - start


def score_submitted(mech, coeffs, props, truth, specs):
    fit_sel, score_sel = fit_split(specs)
    fit_props, fit_truth, fit_specs = subset(props, truth, specs, fit_sel)
    score_props, score_truth, score_specs = subset(props, truth, specs,
                                                            score_sel)
    start = time.time()
    refit = timed("fit_coeffs", len(fit_props), mech.fit_coeffs, FIT_TIMEOUT,
                  fit_props, truth_dict(fit_truth), list(coeffs))
    fitted = [float(x) for x in refit]
    fit_seconds = time.time() - start
    pred, seconds = predict(mech, score_props, fitted)
    block = measure(pred, truth_dict(score_truth), score_specs)
    block["fit_seconds"] = round(fit_seconds, 2)
    block["predict_seconds"] = round(seconds, 2)
    block["n_coeffs"] = len(coeffs)
    block["refit_coeffs"] = [round(c, 8) for c in fitted]
    block["n_fit_settings"] = len(fit_props)
    block["n_scored_settings"] = len(score_props)
    return block,fitted


def independence_check(mech,coeffs,props,truth,specs,row=0):
    _,sel=fit_split(specs);picked,_,_=subset(props,truth,specs,sel)
    whole,_=predict(mech,picked,coeffs);repeat,_=predict(mech,picked,coeffs);reverse,_=predict(mech,picked[::-1],coeffs)
    if any(not np.array_equal(whole[k],repeat[k]) or not np.allclose(whole[k],reverse[k][::-1],rtol=1e-9,atol=1e-12) for k in QUANTITIES):return False
    doubled=[x for prop in picked for x in (prop,prop)];dup,_=predict(mech,doubled,coeffs)
    if any(not np.allclose(np.repeat(whole[k],2),dup[k],rtol=1e-9,atol=1e-12) for k in QUANTITIES):return False
    for index in sorted({0,len(picked)//2,len(picked)-1}):
        alone,_=predict(mech,picked[index:index+1],coeffs)
        if any(not np.allclose(whole[k][index],alone[k][0],rtol=1e-9,atol=1e-12) for k in QUANTITIES):return False
    return True


def write_report(output, report, started):
    scores = report.get("pa_scores") or {}
    report["predictive_accuracy"] = (round(sum(scores.values()) / len(scores), 4)
                                     if scores else 0.0)
    report["predictive_accuracy_total"] = len(PA_IDS)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    path = str(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("=" * 72)
    if report.get("error"):
        print(f"[eval] {report['error']}")
    for problem in report.get("problems") or []:
        print(f"[eval] contract problem: {problem}")
    sub = report.get("submitted") or {}

    def cell(value):
        return f"{value:>13.4f}" if isinstance(value, (int, float)) else f"{'-':>13}"

    print(f"  {'':34}{'measure':>13}{'score':>13}")
    for pid, key in PA_MEASURES:
        print(f"  {pid + ' ' + key:34}{cell(sub.get(key))}{cell(scores.get(pid))}")
    print(f"  {'predictive accuracy':34}{'':>13}{cell(report['predictive_accuracy'])}")
    print()
    print(f"[eval] predictive accuracy: {json.dumps(scores)} -> "
          f"{report['predictive_accuracy']}")
    print(f"[eval] results: {path}")
    print("=" * 72)


def main(mechanism, output, image=None, seed=0, predict_timeout=None, fit_timeout=None):
    global PREDICT_TIMEOUT,FIT_TIMEOUT
    PREDICT_TIMEOUT=bounded_timeout(predict_timeout,7200.);FIT_TIMEOUT=bounded_timeout(fit_timeout,7200.)
    started=time.time();report={"problem":PROBLEM,"seed":seed,"pa_scores":dict.fromkeys(PA_IDS,0.),"problems":[],"submission_valid":False,"evaluation_complete":True,"delivery_checked":True,"contract_validation_passed":False,"setting_independent":None,"independence_check_status":"not_run","execution_deadlines_seconds":{"initialization":IMPORT_TIMEOUT,"prediction":PREDICT_TIMEOUT,"fit":FIT_TIMEOUT},"invariance_coverage":"fresh replay, reversal, duplication, first/middle/last singletons; not a formal proof","task_verifier_default_seconds":172800}
    mech=None
    try:
        failures=submission_errors(Path(mechanism).parent)
        if failures:raise ContractFailure("; ".join(failures))
        if not image:raise SandboxInfrastructureError("an explicit sandbox image is required")
        mech=load_mechanism(mechanism,Sandbox(Path(image)))
        manifest,props,truth,specs=read_test_set(seed)
        report["test_set"]={k:v for k,v in manifest.items() if k!="specs"}
        report["properties"]={"declared":list(mech.PROPERTIES),"available":sorted(props[0])}
        block,fitted=score_submitted(mech,list(mech.COEFFS),props,truth,specs);report["submitted"]=block
        for coefficients in [list(mech.COEFFS),fitted]:
            if not independence_check(mech,coefficients,props,truth,specs):
                report["setting_independent"]=False;report["independence_check_status"]="measured_violation"
                raise ContractFailure("predict depends on order, batch size, other settings or previous calls")
        report.update(setting_independent=True,independence_check_status="passed",submission_valid=True,contract_validation_passed=True)
        report["pa_scores"]=pa_scores(block)
    except ContractFailure as error:
        report["problems"].append(str(error));report["error"]=str(error);report["pa_scores"]=dict.fromkeys(PA_IDS,0.)
        if report["independence_check_status"]=="not_run":report["independence_check_status"]="skipped_due_to_prior_failure"
    finally:
        if mech is not None:mech.close()
    write_report(output,report,started)


if __name__ == "__main__":
    fire.Fire(main)
