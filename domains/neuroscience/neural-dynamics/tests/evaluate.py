import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEST_SET_FILE = HERE / "test_set" / "heldout.npz"
TEST_SET_MANIFEST = HERE / "test_set" / "manifest.json"
PROBLEM = "neural-dynamics"

STATE_CELLS = {"forward": ["AVBL", "AVBR", "PVCL", "PVCR"],
               "backward": ["AVAL", "AVAR", "AVDL", "AVDR"],
               "turn": ["RIVL", "RIVR", "VC1", "VC2", "VC3"]}
RHYTHM_CELLS = [f"DA{i}" for i in range(1, 10)] + [f"VA{i}" for i in range(1, 13)]
PANEL_CORD = ([f"DB{i}" for i in range(1, 8)] + [f"VB{i}" for i in range(1, 12)]
              + [f"DD{i}" for i in range(1, 7)]
              + [f"VD{i}" for i in range(1, 14) if i != 11])
PANEL_OTHER = ([f"AS{i}" for i in range(1, 12)]
               + ["SMDVL", "SMDVR", "RMDDL", "RMEV", "AIBL", "AIBR", "DVA", "PVR"])
PANEL = PANEL_CORD + PANEL_OTHER
RESPONSE_FLOOR = 1e-8
N_SETTINGS = 100
DURATION_MS = 3000.0
DT_MS = 0.025
SAVE_EVERY_MS = 5.0
SETTLE_MS = 300.0
GUARD_MS = 150.0
PHASE_BINS = 24
PARAMETER_SET = "C1"
PROTOCOL_VERSION = 3
FAMILIES = {"standard": 60, "wide_range": 16, "repeated_state": 10,
            "rhythm_only": 4, "state_only": 4, "two_states": 6}
RANGES = {"standard": {"state_pa": (9.0, 16.0), "rhythm_pa": (1.0, 4.0),
                       "period_ms": (220.0, 420.0), "waves": (1.0, 2.2),
                       "epoch_ms": (700.0, 1500.0)},
          "wide": {"state_pa": (6.0, 20.0), "rhythm_pa": (0.5, 5.0),
                   "period_ms": (180.0, 520.0), "waves": (0.6, 3.0),
                   "epoch_ms": (500.0, 2000.0)}}
PER_NEURON_R2_FLOOR = 0.0
SIGN_RELATIVE_FLOOR = 0.10
PA_IDS = ["PA1", "PA2", "PA3", "PA5", "PA6", "PA7", "PA8"]

REQUIRED_MEMBERS = ("PROPERTIES", "COEFFS", "predict_activity", "fit_coeffs")
MAX_COEFFS = 10
ALLOWED_IMPORTS = ("numpy", "scipy")
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0
IMPORT_TIMEOUT = 7200.0
MAX_PREDICT_CALLS = 54  # six coefficient/input combinations, at most nine calls each
MAX_FIT_CALLS = 10      # five fits, each independently repeated once
JUDGE_PHASES = 4
JUDGE_PHASE_SECONDS = 7200
VERIFIER_BUDGET_SECONDS = 12 * 3600

def maximum_verifier_seconds():
    return (IMPORT_TIMEOUT + MAX_PREDICT_CALLS * PREDICT_TIMEOUT
            + MAX_FIT_CALLS * FIT_TIMEOUT + JUDGE_PHASES * JUDGE_PHASE_SECONDS)

NO_BASELINES = {"r2_state_only": None, "r2_state_independent": None}


def driven_cells():
    return sorted(set(sum(STATE_CELLS.values(), []) + RHYTHM_CELLS))


def fingerprint(seed):
    payload = json.dumps({
        "n_settings": N_SETTINGS, "seed": seed, "duration_ms": DURATION_MS,
        "dt_ms": DT_MS, "save_every_ms": SAVE_EVERY_MS, "settle_ms": SETTLE_MS,
        "parameter_set": PARAMETER_SET, "protocol_version": PROTOCOL_VERSION,
        "families": FAMILIES, "ranges": RANGES, "state_cells": STATE_CELLS,
        "rhythm_cells": RHYTHM_CELLS, "panel": PANEL,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_test_set():
    d = np.load(TEST_SET_FILE, allow_pickle=False)
    props = {k: d[k].astype(np.float64)
             for k in ("t", "drive", "driver", "chem", "elec", "baseline", "period_ms")}
    return (props, d["truth"].astype(np.float64), json.loads(str(d["specs"])),
            props["chem"], props["elec"], props["baseline"])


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


def pooled_r2(pred, truth):
    if not usable(pred, truth):
        return None
    return float(1 - np.mean((pred - truth) ** 2) / max(np.var(truth), 1e-30))


def responds(truth, rows=None):
    sel = np.arange(truth.shape[1]) if rows is None else np.asarray(rows)
    return np.array([k for k in sel if truth[:, k, :].std() > RESPONSE_FLOOR])


def per_neuron_r2(pred, truth):
    if not usable(pred, truth):
        return None
    out = []
    for k in responds(truth):
        y = truth[:, k, :]
        out.append(float(1 - np.mean((pred[:, k, :] - y) ** 2) / max(np.var(y), 1e-30)))
    return out


def median_nrmse(pred, truth):
    if not usable(pred, truth):
        return None
    vals = []
    for i in range(truth.shape[0]):
        rmse = float(np.sqrt(np.mean((pred[i] - truth[i]) ** 2)))
        vals.append(rmse / max(float(np.std(truth[i])), 1e-30))
    return float(np.median(vals))


def fast_component(x, t, period_ms):
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    return np.asarray(x) - moving_average(x, round(period_ms / max(dt, 1e-9)))


def fast_r2(pred, truth, t, period_ms, rows=None):
    if not usable(pred, truth):
        return None
    num = den = 0.0
    values = []
    for i in range(truth.shape[0]):
        p = fast_component(pred[i], t, period_ms[i])
        y = fast_component(truth[i], t, period_ms[i])
        if rows is not None:
            p, y = p[rows], y[rows]
        num += float(np.sum((p - y) ** 2))
        den += float(np.sum((y - y.mean()) ** 2))
        values.append(float(np.var(y)))
    if den <= 0:
        return None
    return float(1 - num / den)


def state_masks(spec, t):
    settled = np.ones(len(t), dtype=bool)
    for e in spec["epochs"]:
        settled &= ~((t >= e["start_ms"]) & (t < e["start_ms"] + GUARD_MS))
    masks = {}
    for state in STATE_CELLS:
        m = np.zeros(len(t), dtype=bool)
        for e in spec["epochs"]:
            if e["states"] == [state]:
                m |= (t >= e["start_ms"]) & (t < e["end_ms"])
        masks[state] = m & settled
    return masks


def phase_amplitude(x, phase, mask):
    if mask.sum() < 3 * PHASE_BINS:
        return 0.0
    y = x[mask] - x[mask].mean()
    c = (np.cos(phase[mask]) * y).mean()
    s = (np.sin(phase[mask]) * y).mean()
    return float(2 * np.hypot(c, s))


def per_state_amplitudes(activity, spec, t):
    phase = np.mod(2 * np.pi * t / spec["period_ms"], 2 * np.pi)
    masks = state_masks(spec, t)
    return np.array([[phase_amplitude(activity[k], phase, masks["forward"]),
                      phase_amplitude(activity[k], phase, masks["backward"])]
                     for k in range(activity.shape[0])])


def eligible_settings(specs):
    out = []
    for i, s in enumerate(specs):
        if s["rhythm_pa"] <= 0:
            continue
        alone = {e["states"][0] for e in s["epochs"] if len(e["states"]) == 1}
        if {"forward", "backward"} <= alone:
            out.append(i)
    return out


def amplitude_agreement(pred, truth, specs, t, rows=None):
    sel = slice(None) if rows is None else rows
    idx = eligible_settings(specs)
    if not idx or not usable(pred, truth):
        return {"amplitude_r": None, "sign_fraction": None, "n_settings": len(idx),
                "n_pairs": 0}
    amp_true = np.concatenate([per_state_amplitudes(truth[i][sel], specs[i], t)
                               for i in idx])
    amp_pred = np.concatenate([per_state_amplitudes(pred[i][sel], specs[i], t)
                               for i in idx])
    ok = np.all(np.isfinite(amp_pred), axis=1) & np.all(np.isfinite(amp_true), axis=1)
    r = (float(np.corrcoef(amp_pred[ok].ravel(), amp_true[ok].ravel())[0, 1])
         if ok.sum() > 2 else None)
    diff_true = amp_true[:, 0] - amp_true[:, 1]
    diff_pred = amp_pred[:, 0] - amp_pred[:, 1]
    scale = np.maximum(amp_true.max(axis=1), 1e-30)
    clear = ok & (np.abs(diff_true) >= SIGN_RELATIVE_FLOOR * scale)
    sign = (float(np.mean(np.sign(diff_pred[clear]) == np.sign(diff_true[clear])))
            if clear.sum() else None)
    return {"amplitude_r": r, "sign_fraction": sign, "n_settings": len(idx),
            "n_pairs": int(clear.sum())}


def state_channels():
    named = set(sum(STATE_CELLS.values(), []))
    return np.array([i for i, c in enumerate(driven_cells()) if c in named])


def withhold(props, ingredient):
    dt = float(np.median(np.diff(props["t"]))) if len(props["t"]) > 1 else 1.0
    rows = state_channels()
    reduced = dict(props)
    for key in ("drive", "driver"):
        x = np.asarray(props[key], dtype=np.float64)
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            if ingredient == "rhythm":
                out[i] = moving_average(x[i], round(props["period_ms"][i]
                                                    / max(dt, 1e-9)))
            else:
                out[i] = x[i]
                out[i][rows, :] = x[i][rows, :].mean()
        reduced[key] = out
    return reduced


def measure(pred, truth, props, specs, t, baselines, unseen_rows=None):
    r2 = pooled_r2(pred, truth)
    neuron = per_neuron_r2(pred, truth)
    b_rhythm = baselines["r2_state_only"]
    b_state = baselines["r2_state_independent"]
    have = r2 is not None and b_rhythm is not None and b_state is not None
    block = {
        "pooled_r2": r2,
        "per_neuron_r2_median": float(np.median(neuron)) if neuron else None,
        "per_neuron_r2_below_floor": (float(np.mean(np.array(neuron)
                                                    < PER_NEURON_R2_FLOOR))
                                      if neuron else None),
        "median_nrmse": median_nrmse(pred, truth),
        "fast_r2": fast_r2(pred, truth, t, props["period_ms"]),
        "beats_state_only": bool(have and r2 > b_rhythm),
        "beats_state_independent": bool(have and r2 > b_state),
        "input_ablations": {"state_only": b_rhythm, "state_independent": b_state},
        "margin_state_only": (r2 - b_rhythm) if have else None,
        "margin_state_independent": (r2 - b_state) if have else None,
    }
    block["input_ablations_fast"] = {
        name: (fast_r2(np.asarray(baselines[name], dtype=np.float64), truth, t,
                       props["period_ms"])
               if baselines.get(name) is not None else None)
        for name in ("state_only", "state_independent")}
    block.update(amplitude_agreement(pred, truth, specs, t))
    if unseen_rows is not None and usable(pred, truth):
        unseen_rows = responds(truth, unseen_rows)
        agree = amplitude_agreement(pred, truth, specs, t, unseen_rows)
        block["unseen"] = {"pooled_r2": pooled_r2(pred[:, unseen_rows, :],
                                                  truth[:, unseen_rows, :]),
                           "sign_fraction": agree["sign_fraction"],
                           "amplitude_r": agree["amplitude_r"],
                           "n_pairs": agree["n_pairs"],
                           "n_cells": int(len(unseen_rows))}
    return block


def clip01(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(min(1.0, max(0.0, float(value))))




def per_neuron_score(block):
    median = block.get("per_neuron_r2_median")
    below = block.get("per_neuron_r2_below_floor")
    if median is None or below is None:
        return 0.0
    return min(clip01(median), clip01(1.0 - float(below)))


def correlation_score(value):
    return clip01(value)


def sign_score(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return clip01(2.0 * (float(value) - 0.5))


def margin_over_reduced(block):
    return min(clip01(block.get("margin_state_only")),
               clip01(block.get("margin_state_independent")))


def pa_scores(submitted, refit):
    sub = submitted or {}
    rer = refit or {}
    unseen = sub.get("unseen") or {}
    return {
        "PA1": clip01(sub.get("pooled_r2")),
        "PA2": per_neuron_score(sub),
        "PA3": clip01(sub.get("fast_r2")),
        "PA5": correlation_score(sub.get("amplitude_r")),
        "PA6": sign_score(sub.get("sign_fraction")),
        "PA7": correlation_score(unseen.get("amplitude_r")),
        "PA8": clip01(rer.get("pooled_r2")),
    }


def subset(props, sel):
    out = dict(props)
    out["drive"] = props["drive"][sel]
    out["driver"] = props["driver"][sel]
    out["period_ms"] = props["period_ms"][sel]
    return out



# Only these trusted protocol files are imported in the scorer. Submitted code
# is executed exclusively by a fresh input-only container, never by import/fork.
def _protocol(name):
    spec = importlib.util.spec_from_file_location("neural_dynamics_" + name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_contract = _protocol("mechanism_contract")
_sandbox = _protocol("mechanism_sandbox")
validate_source, ContractError = _contract.validate_source, _contract.ContractError
Sandbox, ContractFailure = _sandbox.Sandbox, _sandbox.ContractFailure
SandboxInfrastructureError = _sandbox.SandboxInfrastructureError
REQUIRED_FILES = ("mechanism.md", "mechanism.py", "experiment.log")
MAX_BYTES = 1024 ** 3


def submission_errors(folder):
    """Reject missing files, symlinks, special files and oversized artifacts."""
    import stat
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        return ["submission must be a real directory"]
    failures, total = [], 0
    for name in REQUIRED_FILES:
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
    if total > MAX_BYTES:
        failures.append("submission exceeds 1 GiB")
    return sorted(set(failures))


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def expected_shape(props):
    return (len(props["period_ms"]), len(props["baseline"]), len(props["t"]))


def project_properties(props, declarations):
    # A declaration is an enforced allowlist, not advisory metadata.
    if not set(declarations) <= _contract.PROPERTY_NAMES:
        raise ContractFailure("unknown declared property")
    return {name: json_value(props[name]) for name in declarations}


class Mechanism:
    """Data-only submission handle; no submitted callable enters this process."""
    def __init__(self, path, metadata, sandbox):
        self.path, self.sandbox = Path(path), sandbox
        self.PROPERTIES, self.COEFFS = metadata["properties"], metadata["coeffs"]
        self.probe_log = []

    def invoke(self, operation, props, coeffs, activity=None):
        started = time.monotonic()
        budget = FIT_TIMEOUT if operation == "fit" else PREDICT_TIMEOUT
        request = {"operation": operation,
                   "props": project_properties(props, self.PROPERTIES),
                   "shape": list(expected_shape(props)), "coeffs": json_value(coeffs)}
        if operation == "fit":
            if activity is None:
                raise ValueError("trusted fit request is missing its training activity")
            request["activity"] = json_value(activity)
        elif activity is not None:
            raise ValueError("prediction must never receive target activity")
        remaining = budget - (time.monotonic() - started)
        if remaining <= 0:
            raise SandboxInfrastructureError("trusted input preparation exhausted the call deadline")
        return self.sandbox.invoke(self.path, request, remaining)


def load_mechanism(path, sandbox):
    try:
        source = _sandbox._read_regular(Path(path), _contract.MAX_SOURCE_BYTES).decode("utf-8")
        metadata = validate_source(source)
    except (OSError, ValueError, UnicodeError) as error:
        raise ContractFailure(f"invalid mechanism.py: {error}") from error
    observed = sandbox.invoke(Path(path), {"operation": "validate"}, IMPORT_TIMEOUT)
    if observed != metadata:
        raise ContractFailure("import changed the literal interface declarations")
    return Mechanism(path, metadata, sandbox)


def read_test_set(seed):
    manifest = json.loads(TEST_SET_MANIFEST.read_text())
    if manifest.get("fingerprint") != fingerprint(seed):
        raise RuntimeError("held-out dataset fingerprint does not match the scoring protocol")
    props, truth, specs = load_test_set()[:3]
    if len(specs) != N_SETTINGS or expected_shape(props) != truth.shape:
        raise RuntimeError("held-out dataset dimensions are inconsistent")
    if not all(np.all(np.isfinite(value)) for value in [truth, *props.values()]):
        raise RuntimeError("held-out dataset contains non-finite values")
    return props, truth, specs, manifest


def neuron_subset(props, rows):
    result = dict(props)
    for name in ("chem", "elec", "baseline"):
        result[name] = props[name][rows]
    return result


def predict(mech, props, coeffs):
    started = time.monotonic()
    try:
        pred = np.asarray(mech.invoke("predict", props, list(coeffs)), dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as error:
        raise ContractFailure(f"prediction is not a numerical array: {error}") from error
    if pred.shape != expected_shape(props) or not np.all(np.isfinite(pred)):
        raise ContractFailure("predict_activity must return finite (N, K, T) activity")
    return pred, time.monotonic() - started


def fitted_coeffs(mech, props, activity, coeffs):
    started = time.monotonic()
    values = mech.invoke("fit", props, list(coeffs), activity)
    if (not isinstance(values, (list, tuple)) or len(values) != len(coeffs)
            or len(values) > MAX_COEFFS or any(type(c) not in (int, float) for c in values)
            or not np.all(np.isfinite(values))):
        raise ContractFailure("fit_coeffs must return the same number of finite numerical coefficients")
    repeated = mech.invoke("fit", props, list(coeffs), activity)
    if not np.array_equal(values, repeated):
        raise ContractFailure("fit_coeffs must be deterministic across fresh sandboxes")
    return [float(value) for value in values], time.monotonic() - started


def independence_check(mech, coeffs, props, whole=None):

    whole = predict(mech, props, coeffs)[0] if whole is None else whole
    repeated = predict(mech, props, coeffs)[0]
    if not np.array_equal(whole, repeated):
        raise ContractFailure("predict_activity changes across fresh identical calls")
    n, k, _ = expected_shape(props)
    reverse = predict(mech, neuron_subset(subset(props, np.arange(n)[::-1]),
                                         np.arange(k)[::-1]), coeffs)[0]
    if not np.allclose(whole, reverse[::-1, ::-1], rtol=1e-8, atol=1e-12):
        raise ContractFailure("prediction depends on setting/neuron order")
    setting_probes = sorted({0, n // 2, n - 1})
    neuron_probes = sorted({0, k // 2, k - 1})
    for row in setting_probes:
        alone = predict(mech, subset(props, [row]), coeffs)[0]
        if not np.allclose(whole[row:row+1], alone, rtol=1e-8, atol=1e-12):
            raise ContractFailure("prediction depends on other settings or batch size")
    for neuron in neuron_probes:
        alone = predict(mech, neuron_subset(props, [neuron]), coeffs)[0]
        if not np.allclose(whole[:, neuron:neuron+1], alone, rtol=1e-8, atol=1e-12):
            raise ContractFailure("prediction depends on other panel neurons or row identity")
    return {"coverage": "sampled", "shape": list(expected_shape(props)),
            "setting_indices": setting_probes, "neuron_indices": neuron_probes,
            "full_reversal": True, "fresh_replay": True, "passed": True}


def checked_prediction(mech, props, coeffs, label="prediction"):
    pred, seconds = predict(mech, props, coeffs)
    coverage = independence_check(mech, coeffs, props, pred)
    if hasattr(mech, "probe_log"):
        mech.probe_log.append(dict(coverage, label=label))
    return pred, seconds


def measure_ablations(mech, coeffs, fit_props, fit_truth, score_props, label="reduced"):
    # Crucial: reduced fits use exactly the same designated FIRST HALF as the
    # main refit. Score-half targets are never supplied to any submitted code.
    out = {}
    for name, ingredient in (("state_only", "rhythm"), ("state_independent", "state")):
        reduced_fit = withhold(fit_props, ingredient)
        fitted, seconds = fitted_coeffs(mech, reduced_fit, fit_truth, coeffs)
        prediction, _ = checked_prediction(mech, withhold(score_props, ingredient), fitted, label + "_" + name)
        out[name] = prediction
        out[name + "_fit_seconds"] = seconds
    return out


def score_ablations(predictions, truth):
    return {**predictions, **{f"r2_{name}": pooled_r2(predictions[name], truth)
                              for name in ("state_only", "state_independent")}}


def other_rows(truth):
    return responds(truth, [PANEL.index(cell) for cell in PANEL_OTHER])


def score_all(mech, props, truth, specs):
    half = len(specs) // 2
    fit_rows, test_rows = np.arange(half), np.arange(half, len(specs))
    fit_props, fit_truth = subset(props, fit_rows), truth[fit_rows]
    test_props, test_truth = subset(props, test_rows), truth[test_rows]
    submitted, predict_seconds = checked_prediction(mech, props, mech.COEFFS, "submitted")
    sub_reduced = measure_ablations(mech, mech.COEFFS, fit_props, fit_truth, props, "submitted")
    sub = measure(submitted, truth, props, specs, props["t"],
                  score_ablations(sub_reduced, truth), other_rows(truth))
    fitted, fit_seconds = fitted_coeffs(mech, fit_props, fit_truth, mech.COEFFS)
    refit, refit_predict_seconds = checked_prediction(mech, test_props, fitted, "refit")
    refit_reduced = measure_ablations(mech, fitted, fit_props, fit_truth, test_props, "refit")
    rer = measure(refit, test_truth, test_props, [specs[i] for i in test_rows], props["t"],
                  score_ablations(refit_reduced, test_truth))
    sub.update(predict_seconds=predict_seconds, n_coeffs=len(mech.COEFFS))
    rer.update(fit_seconds=fit_seconds, refit_predict_seconds=refit_predict_seconds,
               refit_coeffs=fitted)
    return sub, rer




def finite_report(value):
    if isinstance(value, dict):
        return {key: finite_report(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_report(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return json_value(value)


def write_report(output, report, started):
    report["predictive_accuracy"] = round(float(np.mean(list(report["pa_scores"].values()))), 4)
    report["predictive_accuracy_total"] = len(PA_IDS)
    report["wall_clock_seconds"] = round(time.monotonic() - started, 2)
    target = Path(output);target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(finite_report(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"submission_valid": report["submission_valid"],
                      "pa_scores": report["pa_scores"], "failures": report["failures"]}))


def bounded_timeout(value, maximum):
    value = maximum if value is None else float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("evaluation timeout must be positive and finite")
    return max(7200.0, value)


def main(mechanism, output, image=None, seed=0, predict_timeout=None, fit_timeout=None):
    global PREDICT_TIMEOUT, FIT_TIMEOUT
    PREDICT_TIMEOUT = bounded_timeout(predict_timeout, 7200.0)
    FIT_TIMEOUT = bounded_timeout(fit_timeout, 7200.0)
    started = time.monotonic()
    path = Path(mechanism)
    report = {"problem": PROBLEM, "seed": seed, "submission_valid": False,
              "evaluation_complete": True, "evaluation_stage": "predictive_evaluation",
              "pa_scores": dict.fromkeys(PA_IDS, 0.0), "failures": submission_errors(path.parent),
              "fit_boundary": {"fit_settings": list(range(50)),
                               "refit_score_settings": list(range(50, 100)),
                               "submitted_score_settings": list(range(100)),
                               "reduced_fits_use_only_fit_settings": True},
              "execution_boundary": "fresh_apptainer_no_network_data_only_json",
              "invariance_coverage": "first/middle/last singletons, full reversal and fresh replay; not a formal proof",
              "sum_of_individual_limits_seconds": maximum_verifier_seconds(),
              "task_verifier_default_seconds": VERIFIER_BUDGET_SECONDS,
              "budget_note": "Per-call limits share the task total; their sum does not extend the total deadline",
              "execution_deadlines_seconds": {"import": IMPORT_TIMEOUT,
                                               "predict": PREDICT_TIMEOUT, "fit": FIT_TIMEOUT}}
    if report["failures"]:
        write_report(output, report, started)
        return
    if image is None:
        raise SandboxInfrastructureError("neural evaluation requires an explicit isolated worker image")
    sandbox = Sandbox(Path(image))
    try:
        mech = load_mechanism(path, sandbox)
        props, truth, specs, manifest = read_test_set(seed)
        report["test_set"] = {key: value for key, value in manifest.items() if key != "specs"}
        with np.errstate(all="ignore"):
            report["submitted"], report["refit"] = score_all(mech, props, truth, specs)
        report["submission_valid"] = True
        report["sampled_invariance_checks_passed"] = True
        report["invariance_probes"] = mech.probe_log
        report["diagnostics"] = {"pooled_r2_ablation_margin": margin_over_reduced(report["submitted"])}
        report["scoring_protocol"] = "heldout-prediction-with-ablation-diagnostics-v2"
        report["pa_scores"] = pa_scores(report["submitted"], report["refit"])
    except SandboxInfrastructureError:
        raise  # Environment failure is not scientific zero and must fail the pipeline.
    except (ContractError, ContractFailure) as error:
        report["failures"].append(str(error))
        report["sampled_invariance_checks_passed"] = False
    write_report(output, report, started)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predict-timeout", type=float)
    parser.add_argument("--fit-timeout", type=float)
    main(**vars(parser.parse_args()))
