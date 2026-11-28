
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
                                MODULE_EXPORTS, SAFE_BUILTIN_NAMES, validate_source)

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
    operation = request.get("operation")
    if operation not in ("validate", "predict", "fit"):
        raise ContractError("unknown worker operation")
    safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = numerical_import
    namespace = {"__builtins__": safe_builtins, "__name__": "agent_mechanism"}
    # This is the only execution of submitted source. Its host is the disposable
    # sandbox interpreter, never the scoring parent or its forked child.
    exec(compile(source, "/input/mechanism.py", "exec", dont_inherit=True), namespace)
    live = {"properties": list(namespace["PROPERTIES"]),
            "coeffs": numeric_coefficients(namespace["COEFFS"], len(declaration["coeffs"]))}
    if live != declaration or any(not callable(namespace.get(name)) for name in REQUIRED_FUNCTIONS):
        raise ContractError("executed interface differs from the source declarations")
    # Freeze the two permitted module-level values so aliases cannot mutate
    # their state either. All per-call numerical arrays remain local inputs.
    namespace["PROPERTIES"] = tuple(namespace["PROPERTIES"])
    namespace["COEFFS"] = tuple(namespace["COEFFS"])
    if operation == "validate":
        return live
    coefficients = numeric_coefficients(request.get("coeffs"), len(declaration["coeffs"]))
    props = request.get("props")
    if not isinstance(props, dict) or set(props) != set(declaration["properties"]):
        raise ContractError("props must contain exactly the declared input names")
    props = {key: numeric_array(value) for key, value in props.items()}
    expected = request.get("shape")
    if (not isinstance(expected, list) or len(expected) != 3
            or any(type(size) is not int or size < 1 for size in expected)
            or math.prod(expected) > MAX_OUTPUT_ELEMENTS):
        raise ContractError("invalid expected output shape")
    n, k, t = expected
    channels = []
    for name, value in props.items():
        if name in ("t", "baseline", "period_ms"):
            want = {"t": (t,), "baseline": (k,), "period_ms": (n,)}[name]
            if value.shape != want:
                raise ContractError(f"props[{name!r}] has the wrong shape")
        elif name in ("drive", "driver"):
            if value.ndim != 3 or value.shape[0] != n or value.shape[2] != t:
                raise ContractError(f"props[{name!r}] must have shape (N, C, T)")
            channels.append(value.shape[1])
        else:
            if value.ndim != 2 or value.shape[0] != k:
                raise ContractError(f"props[{name!r}] must have shape (K, C)")
            channels.append(value.shape[1])
    if channels and (min(channels) < 1 or len(set(channels)) != 1):
        raise ContractError("driven-cell dimensions disagree")
    if operation == "predict":
        result = namespace["predict_activity"](props, coefficients)
    else:
        activity = numeric_array(request.get("activity"))
        if activity.shape != tuple(expected):
            raise ContractError("fit activity must match (N, K, T)")
        result = namespace["fit_coeffs"](props, activity, coefficients)
        return numeric_coefficients(result, len(coefficients))
    result = numeric_array(result)
    if result.shape != tuple(expected):
        raise ContractError(f"predict_activity output must have shape {tuple(expected)}")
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
