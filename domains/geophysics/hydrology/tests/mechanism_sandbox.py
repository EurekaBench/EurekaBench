"""Run only recover(data) in a new offline GPU sandbox; fail closed without it."""
import io
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import zipfile
import numpy as np
from mechanism_contract import ContractFailure, validate_data

MAX_LOG_BYTES = 2 * 1024 * 1024
MODEL_READY = b"EUREKA_HYDROLOGY_READY\n"

class SandboxInfrastructureError(RuntimeError):
    pass

SUPERVISOR = r"""
import os,signal,subprocess,sys
if os.getpid()!=1:
    raise RuntimeError('a private PID namespace with trusted PID 1 is required')
child=subprocess.Popen([sys.executable,'-I','/runner/mechanism_worker.py'])
try:code=child.wait()
finally:
    try:os.kill(-1,signal.SIGKILL)
    except ProcessLookupError:pass
raise SystemExit(code if code>=0 else 128-code)
"""


def container_command(root, image):
    runtime = shutil.which('apptainer') or shutil.which('singularity')
    if not runtime:
        raise SandboxInfrastructureError('Apptainer/Singularity is required; host execution fallback is forbidden')
    nvccli = bool(shutil.which('nvidia-container-cli'))
    cards = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    visible = ','.join(str(i) for i in range(len(cards.split(',')))) if nvccli else cards
    command = [runtime, 'exec', '--containall', '--cleanenv', '--no-home', '--no-mount',
               'home,tmp,hostfs,cwd,bind-paths', '--net', '--network', 'none', '--writable-tmpfs',
               '--pid', '--no-init', '--userns', '--drop-caps', 'ALL', '--nv',
               *(['--nvccli'] if nvccli else []), '--pwd', '/tmp']
    for name, target, mode in [('runner','/runner','ro'),('submission','/submission','ro'),
                               ('input','/input','ro'),('output','/output','rw'),('tmp','/tmp','rw')]:
        source = root/name
        if any(c in str(source) for c in (':',',','\n')):
            raise SandboxInfrastructureError('unsupported sandbox path')
        command += ['--bind', f'{source}:{target}:{mode}']
    command += ['--env',f'CUDA_VISIBLE_DEVICES={visible}',image,'env','HOME=/tmp','TMPDIR=/tmp',
                'XDG_CACHE_HOME=/tmp/cache','CUDA_CACHE_PATH=/tmp/cuda','TRITON_CACHE_DIR=/tmp/triton',
                'PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4',
                'python3','-I','/runner/supervisor.py']
    return command


def read_result(path, n):
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>n*15*8+65536:
            raise ContractFailure('unsafe or oversized recover output')
        with os.fdopen(fd,'rb',closefd=False) as stream:
            raw=stream.read(n*15*8+65537)
    finally:os.close(fd)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries=archive.infolist()
            if len(entries)!=1 or entries[0].filename!='recovered.npy' or entries[0].file_size>n*15*8+4096:
                raise ContractFailure('recover output has unexpected entries or uncompressed size')
            array=archive.read(entries[0])
        stream=io.BytesIO(array)
        version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:raise ContractFailure('unsupported output array format')
        if shape!=(n,15) or dtype!=np.dtype('float64'):
            raise ContractFailure('recover output shape/dtype mismatch')
        value=np.load(io.BytesIO(array),allow_pickle=False)
        if not np.isfinite(value).all():raise ContractFailure('recover returned nonfinite parameters')
        return value
    except Exception as exc:
        if isinstance(exc,ContractFailure):raise
        raise ContractFailure(f'invalid recover output: {exc}') from exc


class Sandbox:
    def __init__(self,image):
        self.image=Path(image)
        if not self.image.is_file():raise SandboxInfrastructureError('the configured hydrology SIF is missing')

    def recover(self,source,data,timeout=14400):
        timeout=max(7200.,float(timeout))
        if not np.isfinite(timeout):raise ValueError("recover timeout must be finite")
        data=validate_data(data)
        with tempfile.TemporaryDirectory(prefix='hydrology-recover-') as directory:
            root=Path(directory)
            for name in ('runner','submission','input','output','tmp'):(root/name).mkdir()
            simulator_source = Path(os.environ.get("EUREKA_SIMULATOR_SOURCE", str(Path(__file__).resolve().parents[1] / "simulator")))
            public_modules = {'hbv.py': simulator_source.parent / 'environment/hbv.py',
                              'gpu.py': simulator_source / 'gpu.py'}
            for name in ('hbv.py','gpu.py','mechanism_contract.py','mechanism_worker.py'):
                shutil.copyfile(public_modules.get(name, Path(__file__).with_name(name)),root/'runner'/name)
            (root/'runner/supervisor.py').write_text(SUPERVISOR)
            (root/'submission/mechanism.py').write_text(source)
            np.savez(root/'input/records.npz',**data)
            keep=('PATH','HOME','USER','LOGNAME','LANG','LC_ALL','TMPDIR','APPTAINER_CACHEDIR',
                  'APPTAINER_TMPDIR','SINGULARITY_CACHEDIR','SINGULARITY_TMPDIR')
            env={k:os.environ[k] for k in keep if k in os.environ}
            env.update(NVIDIA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES','0'),
                       NVIDIA_DRIVER_CAPABILITIES='compute,utility')
            seconds=run_bounded(container_command(root,str(self.image)),env,timeout)
            try:
                return read_result(root/'output/recovered.npz',len(data['catchment'])),seconds
            except OSError as exc:
                raise ContractFailure(f'recover produced no safe output: {exc}') from exc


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
                if not ready:
                    raise SandboxInfrastructureError("sandbox startup exceeded its execution deadline")
                raise TimeoutError("hydrology recover exceeded its execution deadline")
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
                    raise ContractFailure("hydrology recover exceeded its log limit")
        code = proc.wait(timeout=max(.01, timeout - (time.monotonic() - start)))
        detail = bytes(buffers["stderr"] or buffers["stdout"])[-4000:].decode(errors="replace")
        if not ready:
            raise SandboxInfrastructureError("GPU sandbox initialization failed before submission execution:\n" + detail)
        if code:
            raise ContractFailure("submitted recover failed:\n" + detail)
        return time.monotonic() - start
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
