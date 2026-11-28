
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
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

from mechanism_contract import (ContractError, MAX_COEFFS, MAX_SOURCE_BYTES, REQUIRED_FUNCTIONS,
                                MODULE_EXPORTS, SAFE_BUILTIN_NAMES, MODELS, FRACTIONS, validate_source)

MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_OUTPUT_ELEMENTS = 4096


def numeric_coefficients(values, count=None):
    if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1
            or len(values) > MAX_COEFFS or (count is not None and len(values) != count)):
        raise ContractError("coefficient count changed or exceeds 16")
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
    expected_keys = ({"operation"} if operation == "validate" else
                     {"operation", "model", "log_mhalo", "coeffs"})
    if operation not in ("validate", "predict") or set(request) != expected_keys:
        raise ContractError("unknown operation or unexpected worker inputs")
    safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = numerical_import
    namespace = {"__builtins__": safe_builtins, "__name__": "agent_mechanism"}
    # This is the only execution of submitted source. Its host is the disposable
    # sandbox interpreter, never the scoring parent or its forked child.
    exec(compile(source, "/input/mechanism.py", "exec", dont_inherit=True), namespace)
    live = {"coeffs": numeric_coefficients(namespace["COEFFS"], len(declaration["coeffs"]))}
    if live != declaration or any(not callable(namespace.get(name)) for name in REQUIRED_FUNCTIONS):
        raise ContractError("executed interface differs from the source declarations")
    # Freezing also blocks mutation through local aliases of the declaration.
    namespace["COEFFS"] = tuple(namespace["COEFFS"])
    if operation == "validate":
        return live
    coefficients = numeric_coefficients(request.get("coeffs"), len(declaration["coeffs"]))
    if coefficients != declaration["coeffs"]:
        raise ContractError("this task has no refit interface: use the declared coefficients")
    model = request["model"]
    if not isinstance(model, str) or model not in MODELS:
        raise ContractError("unknown CAMELS model")
    masses = numeric_array(request["log_mhalo"])
    if masses.ndim != 1 or not 0 < len(masses) <= 1024:
        raise ContractError("log_mhalo must have shape (N,), with 1 <= N <= 1024")
    result = namespace["predict_offset"](model, masses, coefficients)
    if not isinstance(result, dict) or set(result) != set(FRACTIONS):
        raise ContractError("predict_offset must return exactly f_b and f_cgm")
    output = {}
    for fraction in FRACTIONS:
        values = numeric_array(result[fraction])
        if values.shape != masses.shape:
            raise ContractError(f"{fraction} output must have shape {masses.shape}")
        output[fraction] = values.tolist()
    return output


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
