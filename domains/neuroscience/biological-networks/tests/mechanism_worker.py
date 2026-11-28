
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

from scipy import optimize, integrate, interpolate, linalg, special, signal, constants
sys.stderr.write("EUREKA_BIOLOGICAL_NETWORKS_WORKER_READY\n"); sys.stderr.flush()

MAX_REQUEST_BYTES = 256 * 1024 * 1024
MAX_OUTPUT_ELEMENTS = 8 * 1024 * 1024


def numeric_coefficients(values, count=None):
    if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1
            or len(values) > MAX_COEFFS or (count is not None and len(values) != count)):
        raise ContractError("coefficient count changed or exceeds the source size bound")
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


def public_props(raw):
    if not isinstance(raw,dict) or set(raw)!={"t","stim","stim_cells","learning_state"}:
        raise ContractError("unexpected public input fields")
    t=numeric_array(raw["t"]);stim=numeric_array(raw["stim"]);states=numeric_array(raw["learning_state"])
    cells=raw["stim_cells"]
    if t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)>0) or stim.ndim!=3 or stim.shape[2]!=len(t):
        raise ContractError("invalid stimulus/time shapes")
    if states.shape!=(stim.shape[0],) or np.any(states!=np.floor(states)) or np.any(states<0) or np.any(states>=3):
        raise ContractError("invalid learning state indices")
    if not isinstance(cells,list) or len(cells)!=stim.shape[1] or any(not isinstance(c,str) for c in cells):
        raise ContractError("invalid public sensory cell names")
    out={"t":t,"stim":stim,"stim_cells":tuple(cells),"learning_state":states.astype(np.int64)}
    for value in out.values():
        if isinstance(value,np.ndarray):value.flags.writeable=False
    return out,(stim.shape[0],len(t))


def execute(source,request):
    declared=validate_source(source)
    fields={'validate':{'operation'},'predict':{'operation','props','coeffs'},'fit':{'operation','props','signals','coeffs'}}
    op=request.get('operation')
    if op not in fields or set(request)!=fields[op]:raise ContractError('unexpected operation/fields')
    safe={name:getattr(builtins,name) for name in SAFE_BUILTIN_NAMES};safe['__import__']=numerical_import
    namespace={'__builtins__':safe,'__name__':'agent_mechanism'}
    exec(compile(source,'/input/mechanism.py','exec',dont_inherit=True),namespace)
    live={'inputs':list(namespace['INPUTS']),'coeffs':numeric_coefficients(namespace['COEFFS'],len(declared['coeffs']))}
    if live!=declared:raise ContractError('executed interface differs from literal declarations')
    namespace['INPUTS']=tuple(namespace['INPUTS']);namespace['COEFFS']=tuple(namespace['COEFFS'])
    if op=='validate':return live
    props,shape=public_props(request['props'])
    selected={name:props[name] for name in live['inputs']}
    coeffs=numeric_coefficients(request['coeffs'],len(live['coeffs']))
    if op=='fit':
        raw=request['signals']
        if not isinstance(raw,dict) or set(raw)!={'reorientation','steering'}:raise ContractError('fit receives only two own fitting signals')
        signals={name:numeric_array(value) for name,value in raw.items()}
        if any(a.shape!=shape for a in signals.values()):raise ContractError('fitting signals have the wrong shape')
        for array in signals.values():array.flags.writeable=False
        result=namespace['fit_coeffs'](selected,signals,list(coeffs))
        return numeric_coefficients(result,len(coeffs))
    out={}
    for name in ('reorientation','steering'):
        result=numeric_array(namespace['predict_'+name](dict(selected),list(coeffs)))
        if result.shape!=shape:raise ContractError('prediction must have shape (N,T)')
        out[name]=result.tolist()
    return out


def main():
    try:
        source=Path('/input/mechanism.py').read_text()
        request=json.loads(Path('/input/request.json').read_text())
        response={'ok':True,'result':execute(source,request)}
    except Exception as exc:
        response={'ok':False,'error':type(exc).__name__+': '+str(exc)}
    Path('/output/response.json').write_text(json.dumps(response,allow_nan=False))

if __name__=='__main__':main()
