"""Trusted one-call worker. Run only in mechanism_sandbox.py's OS jail."""
import builtins
import json
import math
from pathlib import Path
import resource
import socket
import sys

resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import numpy as np
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid
from mechanism_contract import ALLOWED_IMPORTS, ContractFailure, coefficients, validate_source


def archive_call(name, *args, **kwargs):
    with socket.socket(socket.AF_UNIX) as connection:
        # The trusted parent enforces the whole invocation's hard deadline.
        connection.settimeout(None)
        connection.connect('/bridge/archive.sock')
        request = json.dumps({'method': name, 'args': args, 'kwargs': kwargs}).encode() + b'\n'
        if len(request) > 1024 * 1024:
            raise ContractFailure('archive request exceeds 1 MiB')
        connection.sendall(request)
        raw = bytearray()
        while not raw.endswith(b'\n'):
            block = connection.recv(65536)
            if not block or len(raw) + len(block) > 1024 * 1024:
                raise ContractFailure('invalid archive response')
            raw.extend(block)
    result = json.loads(raw)
    if not result.get('ok'):
        raise ContractFailure(result.get('error', 'archive request failed'))
    return result['result']


class Archive:
    def list_simulations(self): return archive_call('list_simulations')
    def get_params(self): return archive_call('get_params')
    def get_group_catalog(self, sim_name, snapshot=90, kind='hydro'):
        return archive_call('get_group_catalog', sim_name, snapshot, kind)
    def get_snapshot(self, sim_name, snapshot=90, kind='hydro'):
        return archive_call('get_snapshot', sim_name, snapshot, kind)
    def get_merger_tree(self, sim_name, kind='hydro', extended=False):
        return archive_call('get_merger_tree', sim_name, kind, extended)


def allowed_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split('.')[0] not in ALLOWED_IMPORTS:
        raise ContractFailure('import is outside the declared scientific Python libraries')
    return builtins.__import__(name, globals, locals, fromlist, level)


def execute(source, request):
    declared = validate_source(source)
    safe = {name: value for name, value in vars(builtins).items() if name not in ('exec', 'eval', 'compile')}
    safe['__import__'] = allowed_import
    scope = {'__name__': 'agent_mechanism', '__builtins__': safe}
    exec(compile(source, '/input/mechanism.py', 'exec', dont_inherit=True), scope)
    if coefficients(scope.get('COEFFS')) != declared:
        raise ContractFailure('executed COEFFS differs from its literal declaration')
    for name in ('predict_profile', 'fit_coeffs'):
        if not callable(scope.get(name)):
            raise ContractFailure('missing callable ' + name)
    operation = request.get('operation')
    if operation == 'validate':
        if set(request) != {'operation'}:
            raise ContractFailure('unexpected validation fields')
        return {'coeffs': declared}
    expected = {'operation', 'props', 'coeffs'} | ({'targets'} if operation == 'fit' else set())
    if operation not in ('predict', 'fit') or set(request) != expected:
        raise ContractFailure('invalid worker operation')
    props = {name: np.asarray(value) for name, value in request['props'].items()}
    required = {'sim_name','host_group_hydro','host_group_nbody','r_over_r200','rho_nbody','r200_nbody'}
    if set(props) != required:
        raise ContractFailure('unexpected physical input fields')
    count, radii = len(props['sim_name']), len(props['r_over_r200'])
    coefs = coefficients(request['coeffs'], len(declared))
    if operation == 'fit':
        targets = np.asarray(request['targets'], dtype=np.float64)
        if targets.shape != (count, radii) or not np.all(np.isfinite(targets)):
            raise ContractFailure('invalid fitting targets')
        result = scope['fit_coeffs'](props, targets, coefs, Archive())
        result = np.asarray(result, dtype=np.float64)
        if result.ndim != 1:
            raise ContractFailure('fit_coeffs must return a coefficient vector')
        return coefficients(result.tolist(), len(declared))
    result = np.asarray(scope['predict_profile'](props, coefs, Archive()), dtype=np.float64)
    if result.shape != (count, radii) or not np.all(np.isfinite(result)):
        raise ContractFailure('predict_profile must return a finite (N, R) array')
    return result.tolist()


def main():
    raw = Path('/input/request.json').read_bytes()
    if len(raw) > 128 * 1024**2:
        raise ContractFailure('request exceeds 128 MiB')
    request = json.loads(raw)
    source = Path('/input/mechanism.py').read_text()
    print('EUREKA_MW_WORKER_READY', flush=True)
    result = execute(source, request)
    with open('/output/result.json', 'x') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__': main()
