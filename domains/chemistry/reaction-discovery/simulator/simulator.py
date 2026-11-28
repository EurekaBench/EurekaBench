import errno
import importlib.util
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading

from secure_io import open_directory, publish_tree, read_at, relative_path, snapshot_tree

COMMANDS = ('supported_elements', 'model_implemented_species', 'validate_smiles', 'smiles_to_xyz', 'load_xyz',
            'single_point', 'optimize', 'neb', 'vibrations', 'ts_optimize', 'irc', 'compare_structures',
            'interpolate_structures', 'get_energy_profile')
VERIFIER_COMMANDS = COMMANDS + ('evaluate',)
PATH_ARGUMENTS = ('xyz_file', 'reactant_xyz', 'product_xyz', 'ts_guess_xyz', 'ts_xyz', 'xyz_file_a', 'xyz_file_b')


class Simulator:
    def __init__(self, export_dir, export_prefix, work_dir, bridge_key=''):
        spec = importlib.util.spec_from_file_location('reaction_blackbox', Path(__file__).with_name('backend.py'))
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.export_dir = Path(export_dir)
        self.workspace = self.export_dir.parent
        self.workspace_fd = open_directory(self.workspace)
        self.export_fd = open_directory(self.export_dir)
        self.export_prefix = export_prefix
        self.work_dir = Path(work_dir); self.work_dir.mkdir(parents=True, exist_ok=True)
        self.bridge_key = bridge_key
        self.lock = threading.RLock()
        self.bb = module.AIMNet2xBlackbox(output_dir=self.work_dir)
        self.bb.get_model()

    def call(self, method, **params):
        if method not in COMMANDS: raise ValueError('unknown simulator method')
        with self.lock, tempfile.TemporaryDirectory(prefix='calculation-', dir=self.work_dir) as temporary:
            private = Path(temporary); inputs = private/'inputs'; outputs = private/'outputs'
            inputs.mkdir(); outputs.mkdir(); mapping = {}
            def pin(path):
                parts = relative_path(path)
                data = read_at(self.workspace_fd, parts)
                target = inputs/f'input_{len(mapping)}.xyz'; target.write_bytes(data)
                mapping[str(target)] = '/workspace/' + '/'.join(parts)
                return str(target)
            for name in PATH_ARGUMENTS:
                if name in params: params[name] = pin(params[name])
            if 'xyz_files' in params:
                if not isinstance(params['xyz_files'], list) or len(params['xyz_files']) > 4096:
                    raise ValueError('xyz_files must be a bounded list')
                params['xyz_files'] = [pin(path) for path in params['xyz_files']]
            self.bb.output_dir = outputs
            try:
                result = getattr(self.bb, method)(**params)
                current = self.export_dir.stat(follow_symlinks=False); pinned = os.fstat(self.export_fd)
                if (current.st_dev, current.st_ino) != (pinned.st_dev, pinned.st_ino):
                    raise ValueError('observation directory was replaced')
                publish_tree(outputs, self.export_fd)
                def translate(value):
                    if isinstance(value, str):
                        if value in mapping: return mapping[value]
                        if value.startswith(str(outputs)+'/'): return self.export_prefix+value[len(str(outputs)):]
                        return value
                    if isinstance(value, list): return [translate(v) for v in value]
                    if isinstance(value, dict): return {k:translate(v) for k,v in value.items()}
                    return value
                return json.loads(json.dumps(translate(result), allow_nan=False))
            except Exception as exc:
                message = str(exc).replace(str(private), '<private>').replace(str(self.workspace), '/workspace')
                raise RuntimeError(f'{type(exc).__name__}: {message}') from None

    def evaluate(self, key, inputs):
        if not isinstance(key, str) or not self.bridge_key or not secrets.compare_digest(key, self.bridge_key):
            raise ValueError('request rejected')
        if not isinstance(inputs, dict) or any(name not in ('mechanism', 'catalysis') or path!='/workspace/'+name
                                               for name,path in inputs.items()):
            raise ValueError('unexpected evaluation inputs')
        tests = Path(os.environ['EUREKA_SESSION'])/'tests'
        with self.lock, tempfile.TemporaryDirectory(prefix='evaluation-', dir=self.work_dir) as temporary:
            private = Path(temporary); command = [sys.executable, str(tests/'evaluate.py'), f'--output_dir={private/"report"}']
            submission_error = None
            for name in inputs:
                try:
                    fd = os.open(name, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW, dir_fd=self.workspace_fd)
                    try: snapshot_tree(fd, private/name)
                    finally: os.close(fd)
                except (ValueError,OSError) as exc:
                    if isinstance(exc,OSError) and exc.errno not in (errno.ENOENT,errno.ELOOP,errno.ENOTDIR,errno.EACCES):raise
                    submission_error = 'unsafe or missing submitted artifact directory: '+name
                command.append(f'--{name}={private/name}')
            if submission_error: command.append('--submission_error='+submission_error)
            completed = subprocess.run(command, cwd=tests, timeout=7200,
                                       env=dict(os.environ, EUREKA_SIMULATOR_SOURCE=str(Path(__file__).resolve().parent)))
            report = private/'report/results.json'
            if completed.returncode or not report.is_file():
                raise RuntimeError(f'reaction evaluation failed with code {completed.returncode}; see simulator log')
            return json.loads(report.read_text())


def command(name):
    def run(self, **params): return self.call(name, **params)
    return run


for name in COMMANDS:
    setattr(Simulator, name, command(name))
