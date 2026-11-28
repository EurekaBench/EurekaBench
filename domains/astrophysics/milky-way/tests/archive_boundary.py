
import hashlib
import errno
import importlib.util
import shutil
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import threading
import time

import h5py

from mechanism_contract import ContractFailure

METHODS = {'list_simulations': (), 'get_params': (),
           'get_group_catalog': ('sim_name', 'snapshot', 'kind'),
           'get_snapshot': ('sim_name', 'snapshot', 'kind'),
           'get_merger_tree': ('sim_name', 'kind', 'extended')}
MAX_MESSAGE = 1024 * 1024


def safe_hdf5(path):
    """Reject external/soft links, virtual datasets and external raw storage."""
    seen = set()
    with h5py.File(path, 'r') as file:
        def walk(group):
            address = h5py.h5o.get_info(group.id).addr
            if address in seen:
                return
            seen.add(address)
            for name in group:
                if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                    raise ContractFailure('archive files may not contain indirect HDF5 links')
                obj = group[name]
                if isinstance(obj, h5py.Group):
                    walk(obj)
                elif obj.is_virtual or obj.external:
                    raise ContractFailure('archive files may not contain external HDF5 storage')
        walk(file)


class ArchiveBoundary:
    def __init__(self, archive, simulations, directory, error_path=None):
        self.archive = archive
        self.allowed = frozenset(str(s) for s in simulations)
        self.root = Path(directory)
        self.files = self.root / 'files'
        self.files.mkdir()
        self.socket_path = self.root / 'archive.sock'
        self.errors = []
        self.error_path = error_path
        self.stop = threading.Event()
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(self.socket_path))
        self.server.listen(16)
        self.server.settimeout(.2)
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.server.close()
        self.thread.join(timeout=2)

    def publish(self, value):
        base = Path(self.archive.bb.data_dir).resolve()
        if isinstance(value, str) and value.startswith(str(base) + '/'):
            source = Path(value).resolve(strict=True)
            if not source.is_relative_to(base) or not source.is_file():
                raise ContractFailure('archive path escaped its private cache')
            name = hashlib.sha256(str(source).encode()).hexdigest() + source.suffix
            destination = self.files / name
            if not destination.exists():
                if h5py.is_hdf5(source):
                    try:
                        safe_hdf5(source)
                    except ContractFailure as exc:
                        raise RuntimeError('the trusted archive file contains external references') from exc
                try:
                    os.link(source, destination)
                except OSError as exc:
                    if exc.errno != errno.EXDEV: raise
                    shutil.copyfile(source, destination)
            return '/archive/' + name
        if isinstance(value, dict):
            return {key: self.publish(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.publish(item) for item in value]
        return value

    def dispatch(self, request):
        if not isinstance(request, dict) or set(request) != {'method', 'args', 'kwargs'}:
            raise ContractFailure('invalid archive request')
        name, args, kwargs = request['method'], request['args'], request['kwargs']
        if name not in METHODS or not isinstance(args, list) or not isinstance(kwargs, dict):
            raise ContractFailure('unknown archive command')
        fields = METHODS[name]
        if len(args) > len(fields) or set(kwargs) - set(fields) or set(fields[:len(args)]) & set(kwargs):
            raise ContractFailure('invalid archive arguments')
        params = {**dict(zip(fields, args)), **kwargs}
        if fields:
            if params.get('sim_name') not in self.allowed:
                raise ContractFailure('archive access is restricted to the hosts in this call')
            if params.get('kind', 'hydro') not in ('hydro', 'nbody'):
                raise ContractFailure('kind must be hydro or nbody')
            if 'snapshot' in params and (type(params['snapshot']) is not int or not 0 <= params['snapshot'] <= 999):
                raise ContractFailure('snapshot must be an integer output number')
            if 'extended' in params and type(params['extended']) is not bool:
                raise ContractFailure('extended must be a boolean')
        return self.publish(getattr(self.archive, name)(**params))

    def serve(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with connection:
                connection.settimeout(30)
                try:
                    data = bytearray()
                    while not data.endswith(b'\n'):
                        block = connection.recv(min(65536, MAX_MESSAGE + 1 - len(data)))
                        if not block:
                            raise ContractFailure('incomplete archive request')
                        data.extend(block)
                        if len(data) > MAX_MESSAGE:
                            raise ContractFailure('archive request exceeds its size limit')
                    response = {'ok': True, 'result': self.dispatch(json.loads(data))}
                except (ContractFailure, ValueError, TypeError) as exc:
                    response = {'ok': False, 'error': str(exc), 'kind': 'contract'}
                except Exception as exc:
                    self.errors.append(f'{type(exc).__name__}: {exc}')
                    if self.error_path:
                        temporary = Path(str(self.error_path) + '.tmp')
                        temporary.write_text(json.dumps(self.errors))
                        os.replace(temporary, self.error_path)
                    response = {'ok': False, 'error': 'the approved archive data could not be prepared', 'kind': 'infrastructure'}
                try:
                    encoded = json.dumps(response, default=lambda x: x.item()).encode() + b'\n'
                    if len(encoded) > MAX_MESSAGE:
                        raise ContractFailure('archive response exceeds its size limit')
                    connection.sendall(encoded)
                except (OSError, ValueError):
                    pass


class ArchiveProcess:

    def __init__(self, archive, simulations, directory):
        self.root = Path(directory)
        self.errors_file = self.root.parent / 'broker-errors.json'
        self.ready = self.root.parent / 'broker-ready'
        source = os.environ.get('EUREKA_MW_ARCHIVE_SOURCE') or str(Path(__file__).resolve().parents[1] / 'simulator/simulator.py')
        if not Path(source).is_file():
            raise RuntimeError('the trusted DREAMS archive implementation is missing')
        config = {'source': source, 'data_dir': archive.bb.data_dir,
                  'hosts': {str(name): archive.hosts[str(name)] for name in simulations},
                  'simulations': [str(name) for name in simulations], 'directory': str(self.root),
                  'ready': str(self.ready), 'errors': str(self.errors_file)}
        path = self.root.parent / 'broker-config.json'
        path.write_text(json.dumps(config, default=lambda value: value.tolist()))
        self.log = (self.root.parent / 'broker.log').open('wb')
        self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(path)],
            stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
            close_fds=True, start_new_session=True)
        deadline = time.monotonic() + 60
        while not self.ready.is_file():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.close()
                raise RuntimeError('the trusted archive process did not initialize; no score is valid')
            time.sleep(.02)

    @property
    def errors(self):
        if self.errors_file.is_file():
            return json.loads(self.errors_file.read_text())
        if self.process.poll() is not None:
            return ['the trusted archive process exited unexpectedly']
        return []

    def close(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        self.log.close()


def main(config_file):
    config = json.loads(Path(config_file).read_text())
    spec = importlib.util.spec_from_file_location('trusted_dreams_backend', config['source'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bb = module.DreamsBlackBox(data_dir=config['data_dir'])
    spec = importlib.util.spec_from_file_location('trusted_mw_archive_evaluator', Path(__file__).with_name('evaluate.py'))
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    archive = evaluator.EvalArchive(bb, config['hosts'])
    bridge = ArchiveBoundary(archive, config['simulations'], config['directory'], error_path=config['errors'])
    Path(config['ready']).touch()
    try:
        bridge.thread.join()
    finally:
        bridge.close()


if __name__ == '__main__':
    main(sys.argv[1])
