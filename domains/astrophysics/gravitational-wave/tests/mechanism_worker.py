
import builtins
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

# NumPy 2.4 removed trapz in favour of the equivalent public trapezoid API.
# Retain the declared numerical API without changing its import/attribute guard.
# This runs only in the fresh trusted worker, before loading the submission.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
elif not hasattr(np, "trapezoid"):
    # NumPy 1.26 provides the same integration operation under trapz.
    np.trapezoid = np.trapz

from mechanism_contract import (ContractError, MAX_COEFFS, MAX_SOURCE_BYTES, REQUIRED_FUNCTIONS,
                                MODULE_EXPORTS, SAFE_BUILTIN_NAMES, PARAM_NAMES, validate_source)

MAX_REQUEST_BYTES = 256 * 1024 * 1024
MAX_OUTPUT_ELEMENTS = 8 * 1024 * 1024


def numeric_coefficients(values, count=None):
    if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1
            or len(values) > MAX_COEFFS or (count is not None and len(values) != count)):
        raise ContractError("coefficient count changed or exceeds 10")
    if any(isinstance(v, (bool, np.bool_, str, bytes)) for v in values):
        raise ContractError("coefficients must be finite numbers")
    result = [float(v) for v in values]
    if not all(math.isfinite(v) for v in result):
        raise ContractError("coefficients must be finite numbers")
    return result


def numeric_array(value):
    result = np.asarray(value, dtype=np.float64)
    if result.size > MAX_OUTPUT_ELEMENTS or not np.all(np.isfinite(result)):
        raise ContractError("result exceeds the numeric size limit or contains a non-finite value")
    return result


def _arrays(value):
    if isinstance(value, dict):
        return {k: _arrays(v) for k, v in value.items()}
    if isinstance(value, list):
        return np.asarray(value, dtype=np.float64)
    return value


def numerical_import(name, globals=None, locals=None, fromlist=(), level=0):
    # NumPy ndarray reductions resolve their C-level helper lazily using the
    # calling frame's import hook, even for allowed expressions such as x.mean().
    # Permit only that exact internal helper and its NumPy 1.x spelling. The
    # static contract still rejects explicit private imports and __import__ in
    # submitted source; these names are NOT added to the public numerical API.
    if not level and not fromlist and name in ("numpy._core._methods", "numpy.core._methods"):
        return builtins.__import__(name, globals, locals, fromlist, level)
    if level or name not in MODULE_EXPORTS:
        raise ContractError(f"import {name!r} is outside the numerical API")
    if any(member not in MODULE_EXPORTS[name] for member in (fromlist or ())):
        raise ContractError("requested import is outside the numerical API")
    return builtins.__import__(name, globals, locals, fromlist, level)


def execute(source, request):
    declaration = validate_source(source)
    if not isinstance(request, dict):
        raise ContractError("worker request must be an object")
    operation = request.get("operation")
    fields = {
        "validate": {"operation"},
        "statistics": {"operation", "props", "params"},
        "predict": {"operation", "stats", "redshifts", "params", "coeffs"},
        "fit": {"operation", "stats", "redshifts", "params", "coeffs", "agwb"},
    }
    if operation not in fields or set(request) != fields[operation]:
        raise ContractError("unexpected worker operation or fields")
    safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = numerical_import
    namespace = {"__builtins__": safe_builtins, "__name__": "agent_mechanism"}
    # Only this disposable sandbox interpreter executes the submission.
    exec(compile(source, "/input/mechanism.py", "exec", dont_inherit=True), namespace)
    live = {"properties": list(namespace["PROPERTIES"]), "statistics": list(namespace["STATISTICS"]),
            "coeffs": numeric_coefficients(namespace["COEFFS"], len(declaration["coeffs"]))}
    if live != declaration or any(not callable(namespace.get(name)) for name in REQUIRED_FUNCTIONS):
        raise ContractError("executed interface differs from the source declarations")
    for name in ("PROPERTIES", "STATISTICS", "COEFFS"):
        namespace[name] = tuple(namespace[name])
    if operation == "validate":
        return live
    params = request["params"]
    if not isinstance(params, dict):
        raise ContractError("params must be an object")
    if operation == "statistics":
        if set(params) != PARAM_NAMES | {"redshift"}:
            raise ContractError("statistics params must contain only cosmology and redshift")
        params = {k: float(numeric_array(v)) for k, v in params.items() if np.ndim(v) == 0}
        if len(params) != len(PARAM_NAMES) + 1:
            raise ContractError("statistics params must be finite scalars")
        props = request["props"]
        if not isinstance(props, dict) or set(props) != set(live["properties"]):
            raise ContractError("props must contain exactly PROPERTIES")
        props = {k: np.asarray(v) for k,v in props.items()}
        sizes=set()
        for value in props.values():
            if (value.dtype.kind not in "biuf" or value.ndim not in (1,2)
                    or value.size > MAX_OUTPUT_ELEMENTS or not np.all(np.isfinite(value))):
                raise ContractError("catalog fields must be finite numeric arrays")
            sizes.add(len(value))
        if len(sizes)>1:
            raise ContractError("catalog fields must share the subhalo axis")
        result = numeric_array(namespace["compute_statistics"](props, params))
        if result.shape != (len(live["statistics"]),):
            raise ContractError("compute_statistics must return one value per statistic")
        return result.tolist()
    coefficients = numeric_coefficients(request["coeffs"], len(declaration["coeffs"]))
    stats, redshifts = numeric_array(request["stats"]), numeric_array(request["redshifts"])
    if (stats.ndim!=3 or stats.shape[2]!=len(live["statistics"]) or stats.shape[0]<1
            or redshifts.shape!=(stats.shape[1],) or stats.shape[1]<1):
        raise ContractError("invalid statistics/redshift shapes")
    if set(params)!=PARAM_NAMES:
        raise ContractError("prediction params must contain only cosmology")
    params={k:numeric_array(v) for k,v in params.items()}
    if any(v.shape!=(stats.shape[0],) for v in params.values()):
        raise ContractError("cosmological arrays must have one value per simulation")
    if operation == "fit":
        truth=numeric_array(request["agwb"])
        if truth.shape!=(stats.shape[0],) or np.any(truth<=0):
            raise ContractError("fit amplitudes must be finite positive training targets")
        result=namespace["fit_coeffs"](stats,redshifts,params,truth,coefficients)
        return numeric_coefficients(result,len(coefficients))
    result=numeric_array(namespace["predict_agwb"](stats,redshifts,params,coefficients))
    if result.shape!=(stats.shape[0],) or np.any(result<=0):
        raise ContractError("predict_agwb must return finite positive shape (n_sims,)")
    return result.tolist()


def read_json(path):
    raw = Path(path).read_bytes()
    if len(raw) > MAX_REQUEST_BYTES:
        raise ContractError("request exceeds size limit")
    def nonfinite(value):
        raise ContractError(f"non-finite JSON number {value}")
    return json.loads(raw, parse_constant=nonfinite)


def main():
    output = Path("/output/response.json")
    try:
        source = Path("/input/mechanism.py").read_bytes()
        if len(source) > MAX_SOURCE_BYTES:
            raise ContractError("mechanism.py exceeds source size limit")
        result = execute(source.decode("utf-8"), read_json("/input/request.json"))
        response = {"ok": True, "result": result}
    except BaseException as exc:
        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:4096]}
    encoded = json.dumps(response, allow_nan=False, separators=(",", ":")).encode()
    # Never follow a link planted by untrusted code. The parent independently
    # rechecks inode type, maximum size and JSON schema before accepting it.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)


if __name__ == "__main__":
    main()
