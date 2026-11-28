
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time


MAX_SOURCE_BYTES = 1024 * 1024
MAX_JSON_BYTES = 256 * 1024 * 1024
MAX_STDERR_BYTES = 8192
MAX_ADDRESS_BYTES = 4 * 1024 ** 3
MAX_FILE_BYTES = 256 * 1024 ** 2
STARTED = b"EUREKA_NEURAL_WORKER_STARTED\n"
RUNNER_FILES = ("mechanism_worker.py", "mechanism_contract.py")


class ContractFailure(RuntimeError):
    """The submitted program failed its executable contract."""


class SandboxInfrastructureError(RuntimeError):
    """The required isolation could not be established; no score is valid."""


def _read_regular(path: Path, limit: int) -> bytes:
    """Open once, refuse links/devices/FIFOs, and read at most limit + 1 bytes."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as handle:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("must be a regular file with exactly one link")
        if metadata.st_size > limit:
            raise ValueError(f"file exceeds {limit} bytes")
        data = handle.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"file exceeds {limit} bytes")
        return data


def _finite_json(value):
    pending = [(value, 0)]
    count = 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if depth > 64 or count > 10_000_000:
            raise ValueError("JSON is too deeply nested or has too many values")
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("JSON object keys must be strings")
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("non-finite JSON number")
        elif not (item is None or isinstance(item, (str, int, bool))):
            raise ValueError(f"unsupported JSON value: {type(item).__name__}")
    return value


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


class Sandbox:
    def __init__(self, image: Path, scratch_parent: Path | None = None):
        self.image = Path(image).resolve()
        self.scratch_parent = Path(scratch_parent).resolve() if scratch_parent is not None else None

    def _copy_runner(self, destination: Path):
        # Never bind this directory: it contains evaluate.py and test_set/.
        for name in RUNNER_FILES:
            source = Path(__file__).resolve().parent / name
            try:
                data = _read_regular(source, MAX_SOURCE_BYTES)
            except (OSError, ValueError) as error:
                raise SandboxInfrastructureError(f"trusted runner {name}: {error}") from error
            (destination / name).write_bytes(data)

    def _command(self, runtime: str, root: Path) -> list[str]:
        bootstrap = (
            "import resource,runpy,sys; "
            f"resource.setrlimit(resource.RLIMIT_AS,({MAX_ADDRESS_BYTES},{MAX_ADDRESS_BYTES})); "
            f"resource.setrlimit(resource.RLIMIT_FSIZE,({MAX_FILE_BYTES},{MAX_FILE_BYTES})); "
            "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
            "sys.stderr.write('EUREKA_NEURAL_WORKER_STARTED\\n'); sys.stderr.flush(); "
            "sys.path.insert(0,'/runner'); "
            "runpy.run_path('/runner/mechanism_worker.py',run_name='__main__')"
        )
        command = [runtime, "exec", "--containall", "--cleanenv", "--no-home",
                   "--no-mount", "home,tmp,hostfs,cwd,bind-paths", "--net", "--network", "none",
                   "--writable-tmpfs", "--pid", "--fakeroot", "--pwd", "/workspace"]
        for name, target, access in (("input", "/input", "ro"), ("runner", "/runner", "ro"),
                                     ("output", "/output", "rw"), ("tmp", "/tmp", "rw")):
            command.extend(["--bind", f"{root / name}:{target}:{access}"])
        # env -i also removes image %environment variables. No host credentials,
        # provider endpoints, proxy sockets, CUDA devices, or Python paths enter.
        command.extend([str(self.image), "/usr/bin/env", "-i",
                        "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/workspace", "TMPDIR=/tmp",
                        "TMP=/tmp", "TEMP=/tmp", "PYTHONDONTWRITEBYTECODE=1",
                        "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                        "/usr/local/bin/python3", "-I", "-B", "-c", bootstrap])
        return command

    def _run(self, runtime: str, root: Path, timeout: float):
        for name in ("runtime-home", "runtime-tmp", "runtime-cache"):
            (root / name).mkdir(mode=0o700)
        # APPTAINER_BIND, SINGULARITYENV_*, PYTHONPATH, LD_PRELOAD, etc. must
        # never be inherited. Even the runtime's HOME and cache are fresh.
        environment = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(root / "runtime-home"), "TMPDIR": str(root / "runtime-tmp"),
            "APPTAINER_TMPDIR": str(root / "runtime-tmp"),
            "APPTAINER_CACHEDIR": str(root / "runtime-cache"),
            "SINGULARITY_TMPDIR": str(root / "runtime-tmp"),
            "SINGULARITY_CACHEDIR": str(root / "runtime-cache"),
        }
        stderr = bytearray()
        started = [False]
        process = None
        reader = None

        def drain(stream):
            overlap = b""
            while True:
                chunk = stream.read1(4096)
                if not chunk:
                    break
                combined = overlap + chunk
                if STARTED in combined:
                    started[0] = True
                overlap = combined[-len(STARTED):]
                stderr.extend(chunk)
                del stderr[:-MAX_STDERR_BYTES]
            stream.close()

        # A simulator RPC may run on a non-main thread, where signal handlers
        # cannot be installed. The caller's cancellation still runs finally.
        previous = None
        if threading.current_thread() is threading.main_thread():
            def interrupted(signum, frame):
                raise SystemExit(128 + signum)
            previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            process = subprocess.Popen(self._command(runtime, root), cwd=root,
                                       env=environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                       close_fds=True, start_new_session=True)
            reader = threading.Thread(target=drain, args=(process.stderr,), daemon=True)
            reader.start()
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if not started[0]:
                    raise SandboxInfrastructureError(
                        f"container startup exceeded the {timeout:g}-second deadline") from None
                raise ContractFailure(f"mechanism exceeded its {timeout:g}-second deadline") from None
        except OSError as error:
            raise SandboxInfrastructureError(f"cannot start isolated mechanism worker: {error}") from error
        finally:
            if process is not None:
                # Killing the namespace's init also kills descendants that have
                # called setsid(). No process is retained between invocations.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if reader is not None:
                reader.join(timeout=5)
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
        if reader is not None and reader.is_alive():
            raise SandboxInfrastructureError("worker pipe survived process cleanup")
        detail = bytes(stderr).decode("utf-8", errors="replace")[-MAX_STDERR_BYTES:]
        if not started[0]:
            raise SandboxInfrastructureError(f"required container isolation did not start (exit {code}): {detail}")
        if code:
            raise ContractFailure(f"isolated mechanism worker exited {code}: {detail}")

    def invoke(self, mechanism: Path, request: dict, timeout: float):
        """Execute one operation with only its explicitly supplied JSON inputs."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        deadline = time.monotonic() + timeout
        if not self.image.is_file():
            raise SandboxInfrastructureError(f"sandbox image is missing: {self.image}")
        runtime = shutil.which("apptainer") or shutil.which("singularity")
        if runtime is None:
            raise SandboxInfrastructureError("Apptainer/Singularity is required; unsandboxed fallback is forbidden")
        if not isinstance(request, dict) or request.get("operation") not in {"validate", "predict", "fit"}:
            raise ValueError("invalid trusted worker request")
        try:
            payload = json.dumps(_finite_json(request), allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError(f"invalid trusted worker request: {error}") from error
        if len(payload) > MAX_JSON_BYTES:
            raise ValueError("trusted worker request exceeds the JSON size limit")
        try:
            source = _read_regular(Path(mechanism), MAX_SOURCE_BYTES)
        except (OSError, ValueError) as error:
            raise ContractFailure(f"mechanism.py cannot be staged: {error}") from error
        if self.scratch_parent is not None:
            self.scratch_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(prefix="neural-mechanism-", dir=self.scratch_parent) as name:
            root = Path(name)
            for child in ("input", "runner", "output", "tmp"):
                (root / child).mkdir(mode=0o700)
            (root / "input/mechanism.py").write_bytes(source)
            (root / "input/request.json").write_bytes(payload)
            self._copy_runner(root / "runner")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SandboxInfrastructureError("trusted staging exhausted the isolated call deadline")
            self._run(runtime, root, remaining)
            try:
                raw = _read_regular(root / "output/response.json", MAX_JSON_BYTES)
                response = _finite_json(json.loads(raw, parse_constant=_bad_constant, object_pairs_hook=_json_pairs))
            except (OSError, ValueError, UnicodeError, RecursionError) as error:
                raise ContractFailure(f"invalid isolated worker response: {error}") from error
            if not isinstance(response, dict) or type(response.get("ok")) is not bool:
                raise ContractFailure("isolated worker response lacks a boolean ok field")
            if not response["ok"]:
                raise ContractFailure(str(response.get("error", "mechanism failed"))[:2048])
            if set(response) != {"ok", "result"}:
                raise ContractFailure("isolated worker response has unexpected fields")
            if time.monotonic() > deadline:
                raise ContractFailure("isolated call exceeded its complete round-trip deadline")
            return response["result"]
