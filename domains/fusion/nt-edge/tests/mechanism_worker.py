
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
                                MODULE_EXPORTS, SAFE_BUILTIN_NAMES, PROPERTY_NAMES, validate_source)

MAX_REQUEST_BYTES = 1024 * 1024 * 1024
MAX_OUTPUT_ELEMENTS = 4 * 1024 * 1024


def numeric_coefficients(values, count=None):
    if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1
            or len(values) > MAX_COEFFS or (count is not None and len(values) != count)):
        raise ContractError("coefficient count changed or exceeds 12")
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


QUANTITIES=('barrier', 'alpha_edge', 'lambda_q', 'q_peak', 'tau_imp')

class PropsView(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return np.asarray([setting[key] for setting in self])
        got = list.__getitem__(self, key)
        return PropsView(got) if isinstance(key, slice) else got

    def keys(self):
        return list(list.__getitem__(self, 0).keys()) if len(self) else []

    def __contains__(self, key):
        if isinstance(key, str):
            return bool(len(self)) and key in list.__getitem__(self, 0)
        return list.__contains__(self, key)

    def get(self, key, default=None):
        return self[key] if key in self else default



def execute(source, request):
    declaration=validate_source(source)
    operation=request.get("operation")
    fields={"validate":{"operation"},"predict":{"operation","props","coeffs"},"fit":{"operation","props","coeffs","targets"}}
    if operation not in fields or set(request)!=fields[operation]:raise ContractError("unexpected worker operation or fields")
    safe={name:getattr(builtins,name) for name in SAFE_BUILTIN_NAMES};safe["__import__"]=numerical_import
    namespace={"__builtins__":safe,"__name__":"agent_mechanism"}
    exec(compile(source,"/input/mechanism.py","exec",dont_inherit=True),namespace)
    live={"properties":list(namespace["PROPERTIES"]),"coeffs":numeric_coefficients(namespace["COEFFS"],len(declaration["coeffs"]))}
    if live!=declaration or any(not callable(namespace.get(name)) for name in REQUIRED_FUNCTIONS):raise ContractError("executed interface differs from literal declarations")
    namespace["PROPERTIES"]=tuple(namespace["PROPERTIES"]);namespace["COEFFS"]=tuple(namespace["COEFFS"])
    if operation=="validate":return live
    coefficients=numeric_coefficients(request["coeffs"],len(declaration["coeffs"]))
    props=request["props"]
    if (not isinstance(props,list) or not props or any(not isinstance(p,dict) or set(p)-set(live["properties"]) for p in props)):
        raise ContractError("props may contain only declared physical fields")
    props=PropsView([{k:_arrays(v) for k,v in p.items()} for p in props])
    if operation=="fit":
        targets=request["targets"]
        if not isinstance(targets,dict) or set(targets)!=set(QUANTITIES):raise ContractError("fit targets must contain the five quantities only")
        targets={k:numeric_array(v) for k,v in targets.items()}
        if any(v.shape!=(len(props),) for v in targets.values()):raise ContractError("fit targets must have one value per training setting")
        return numeric_coefficients(namespace["fit_coeffs"](props,targets,coefficients),len(coefficients))
    result=namespace["predict"](props,coefficients)
    if not isinstance(result,dict) or set(result)!=set(QUANTITIES):raise ContractError("predict must return the five named quantities")
    result={k:numeric_array(v) for k,v in result.items()}
    if any(v.shape!=(len(props),) for v in result.values()):raise ContractError("predict must return five finite arrays with shape (N,)")
    return {k:v.tolist() for k,v in result.items()}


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
