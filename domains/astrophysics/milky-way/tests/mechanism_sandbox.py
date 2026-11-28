"""Fresh readonly input-only OS sandbox for each Milky Way mechanism call."""
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import numpy as np
from archive_boundary import ArchiveProcess
from mechanism_contract import ContractFailure, coefficients, validate_source

MAX_LOG_BYTES = 2 * 1024 * 1024
MODEL_READY = b"EUREKA_MW_WORKER_READY\n"
MAX_JSON_BYTES = 128 * 1024 * 1024
class SandboxInfrastructureError(RuntimeError): pass
EvalEnvironmentError = SandboxInfrastructureError

SUPERVISOR = '\nimport os, signal, subprocess, sys\nif os.getpid() != 1:\n    raise RuntimeError("a private PID namespace with a trusted PID 1 is required")\nchild = subprocess.Popen([sys.executable, "-I", "/runner/mechanism_worker.py"])\ntry:\n    code = child.wait()\nfinally:\n    # kill(-1) is confined to this PID namespace, and excludes this trusted PID 1.\n    try:\n        os.kill(-1, signal.SIGKILL)\n    except ProcessLookupError:\n        pass\nraise SystemExit(code if code >= 0 else 128 - code)\n'

def run_bounded(command, env, timeout):
    """Bound runtime and logs; do not retain a host fork with scorer memory."""
    start = time.monotonic()
    proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True, close_fds=True)
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    ready = False
    selector = selectors.DefaultSelector()
    for name in buffers:
        selector.register(getattr(proc, name), selectors.EVENT_READ, name)
    try:
        while selector.get_map():
            if time.monotonic() - start > timeout:
                raise TimeoutError("mechanism execution exceeded its execution deadline")
            for key, _ in selector.select(min(.25, timeout)):
                block = os.read(key.fd, 65536)
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                buf = buffers[key.data]
                buf.extend(block)
                if key.data == "stdout" and MODEL_READY in buf:
                    ready = True  # irrevocable, set before importing submitted code
                if len(buf) > MAX_LOG_BYTES:
                    raise ValueError("mechanism execution exceeded its log limit")
        code = proc.wait(timeout=max(.01, timeout - (time.monotonic() - start)))
        detail = bytes(buffers["stderr"] or buffers["stdout"])[-4000:].decode(errors="replace")
        if not ready:
            raise EvalEnvironmentError("OS sandbox initialization failed before submission execution:\n" + detail)
        if code:
            raise ValueError("submitted mechanism failed:\n" + detail)
    finally:
        # Killing the namespace's PID 1 also kills setsid()/double-fork descendants.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        selector.close()
        proc.stdout.close()
        proc.stderr.close()


def read_regular(path, limit):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ContractFailure("expected a bounded regular file without links")
        with os.fdopen(fd,'rb',closefd=False) as stream: data=stream.read(limit+1)
    finally: os.close(fd)
    if len(data)>limit: raise ContractFailure("file exceeds its byte limit")
    return data


def command(root, image, has_archive):
    runtime=shutil.which('apptainer') or shutil.which('singularity')
    if not runtime or not image or not Path(image).is_file():
        raise SandboxInfrastructureError('Apptainer and the configured astrophysics SIF are required')
    args=[runtime,'exec','--containall','--cleanenv','--no-home','--no-mount',
          'home,tmp,hostfs,cwd,bind-paths','--net','--network','none','--writable-tmpfs',
          '--pid','--no-init','--fakeroot','--ignore-fakeroot-command','--drop-caps','ALL','--pwd','/tmp']
    binds=[(root/'runner','/runner','ro'),(root/'input','/input','ro'),
           (root/'output','/output','rw'),(root/'tmp','/tmp','rw')]
    if has_archive: binds += [(root/'bridge','/bridge','ro'),(root/'bridge/files','/archive','ro')]
    for source,destination,mode in binds:
        if any(char in str(source) for char in (':',',','\n')):raise SandboxInfrastructureError('unsupported bind path')
        args += ['--bind',f'{source}:{destination}:{mode}']
    return args+[str(image),'env','HOME=/tmp','TMPDIR=/tmp','PYTHONDONTWRITEBYTECODE=1',
                 'OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','python3','-I','/runner/supervisor.py']


class IsolatedMechanism:
    def __init__(self, path, image, predict_timeout=7200, fit_timeout=7200):
        self.source=read_regular(path,1024*1024).decode()
        self.COEFFS=tuple(validate_source(self.source))
        self.image=image
        self.predict_timeout=max(7200,float(predict_timeout))
        self.fit_timeout=max(7200,float(fit_timeout))
        meta=self.request({'operation':'validate'},None,self.predict_timeout)
        if coefficients(meta['coeffs']) != list(self.COEFFS):raise ContractFailure('COEFFS changed during import')

    def request(self, request, archive, timeout):
        with tempfile.TemporaryDirectory(prefix='eureka_mw_') as folder:
            root=Path(folder)
            for name in ('runner','input','output','tmp','bridge'):(root/name).mkdir()
            here=Path(__file__).resolve().parent
            for name in ('mechanism_worker.py','mechanism_contract.py'):
                (root/'runner'/name).write_bytes(read_regular(here/name,1024*1024))
            (root/'runner/mechanism_worker.py').write_text("import sys; sys.path.insert(0,'/runner')\n"+(root/'runner/mechanism_worker.py').read_text())
            (root/'runner/supervisor.py').write_text(SUPERVISOR)
            (root/'input/mechanism.py').write_text(self.source)
            raw=json.dumps(request,allow_nan=False,default=lambda x:x.tolist()).encode()
            if len(raw)>MAX_JSON_BYTES:raise ContractFailure('request exceeds 128 MiB')
            (root/'input/request.json').write_bytes(raw)
            try:
                boundary=ArchiveProcess(archive,request['props']['sim_name'],root/'bridge') if archive else None
            except Exception as exc:
                raise SandboxInfrastructureError('the trusted archive process could not start') from exc
            try:
                keep=('PATH','HOME','USER','LOGNAME','LANG','LC_ALL','TMPDIR',
                      'APPTAINER_CACHEDIR','APPTAINER_TMPDIR','SINGULARITY_CACHEDIR','SINGULARITY_TMPDIR')
                env={name:os.environ[name] for name in keep if name in os.environ}
                try: run_bounded(command(root,self.image,bool(boundary)),env,timeout)
                except SandboxInfrastructureError:raise
                except Exception as exc:
                    if boundary and boundary.errors:raise SandboxInfrastructureError('; '.join(boundary.errors)) from exc
                    raise ContractFailure(str(exc)) from exc
                if boundary and boundary.errors:raise SandboxInfrastructureError('; '.join(boundary.errors))
                return json.loads(read_regular(root/'output/result.json',MAX_JSON_BYTES))
            finally:
                if boundary:boundary.close()

    def predict_profile(self, props, coeffs, archive):
        result=self.request({'operation':'predict','props':props,'coeffs':coefficients(coeffs,len(self.COEFFS))},archive,self.predict_timeout)
        array=np.asarray(result,dtype=float)
        if array.shape!=(len(props['sim_name']),len(props['r_over_r200'])) or not np.all(np.isfinite(array)):
            raise ContractFailure('predict_profile returned an invalid (N, R) array')
        return array

    def fit_coeffs(self, props, targets, coeffs_init, archive):
        result=self.request({'operation':'fit','props':props,'targets':targets,
                            'coeffs':coefficients(coeffs_init,len(self.COEFFS))},archive,self.fit_timeout)
        return coefficients(result,len(self.COEFFS))
