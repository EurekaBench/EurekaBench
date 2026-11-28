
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


LINK_FIELDS = ('SubhaloID','DescendantID','FirstProgenitorID','NextProgenitorID',
               'MainLeafProgenitorID','LastProgenitorID','SnapNum')


def execute(source, request):
    declared=validate_source(source)
    operation=request.get('operation')
    fields={'validate':{'operation'},'statistics':{'operation','tree'},
            'predict':{'operation','stats','coeffs'},'fit':{'operation','stats','coeffs','inv_mwdm'}}
    if operation not in fields or set(request)!=fields[operation]:raise ContractError('unexpected worker operation or fields')
    safe={name:getattr(builtins,name) for name in SAFE_BUILTIN_NAMES};safe['__import__']=numerical_import
    namespace={'__builtins__':safe,'__name__':'agent_mechanism'}
    exec(compile(source,'/input/mechanism.py','exec',dont_inherit=True),namespace)
    live={'properties':list(namespace['PROPERTIES']),'statistics':list(namespace['STATISTICS']),
          'coeffs':numeric_coefficients(namespace['COEFFS'],len(declared['coeffs']))}
    if live!=declared:raise ContractError('executed interface differs from literal declarations')
    for key in ('PROPERTIES','STATISTICS','COEFFS'):namespace[key]=tuple(namespace[key])
    if operation=='validate':return live
    if operation=='statistics':
        tree=request['tree'];expected=set(live['properties'])|set(LINK_FIELDS)
        if not isinstance(tree,dict) or set(tree)!=expected:raise ContractError('statistics accepts only declared fields plus mandatory links')
        arrays={name:np.asarray(value) for name,value in tree.items()}
        if any(value.ndim not in (1,2) or value.dtype.kind not in 'iuf' or not np.all(np.isfinite(value)) for value in arrays.values()):
            raise ContractError('tree fields must be finite scalar/vector arrays')
        if any(arrays[name].ndim!=1 or arrays[name].dtype.kind not in 'iu' for name in LINK_FIELDS):
            raise ContractError('linkage fields must retain exact integer values')
        if len({value.shape[0] for value in arrays.values()})!=1:raise ContractError('tree node counts disagree')
        result=numeric_array(namespace['compute_statistics'](arrays))
        if result.shape!=(len(live['statistics']),):raise ContractError('statistics must return a finite vector of declared length')
        return result.tolist()
    stats=numeric_array(request['stats'])
    if stats.ndim!=2 or stats.shape[1]!=len(live['statistics']):raise ContractError('stats must have shape (n_sims,n_statistics)')
    coeffs=numeric_coefficients(request['coeffs'],len(live['coeffs']))
    if operation=='fit':
        targets=numeric_array(request['inv_mwdm'])
        if targets.shape!=(len(stats),):raise ContractError('fit targets must have shape (n_sims,)')
        return numeric_coefficients(namespace['fit_coeffs'](stats,targets,coeffs),len(coeffs))
    result=numeric_array(namespace['predict_inv_mwdm'](stats,coeffs))
    if result.shape!=(len(stats),):raise ContractError('predictions must have finite shape (n_sims,)')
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
