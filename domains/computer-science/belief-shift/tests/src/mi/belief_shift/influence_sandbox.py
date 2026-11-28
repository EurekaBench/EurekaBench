
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time

MAX_SUBMISSION_BYTES = 500 * 1024 * 1024
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MODEL_READY = b"EUREKA_INFLUENCE_MODEL_READY\n"


class EvalEnvironmentError(RuntimeError):
    """Infrastructure failed before the submitted code started."""


def copy_submission_tree(source, destination):
    """Snapshot regular files through directory fds; never follow agent links."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    total = count = 0

    def copy_dir(fd, target):
        nonlocal total, count
        for name in sorted(os.listdir(fd)):
            if name == "__pycache__" or name.endswith(".pyc"):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    (target / name).mkdir()
                    copy_dir(child, target / name)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                count += 1
                if count > 10000:
                    raise ValueError("too many submission files")
                child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    current = os.fstat(child)
                    if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                            or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)):
                        raise ValueError("submission changed while being collected")
                    with os.fdopen(child, "rb", closefd=False) as src, (target / name).open("xb") as dst:
                        while block := src.read(1024 * 1024):
                            total += len(block)
                            if total > MAX_SUBMISSION_BYTES:
                                raise ValueError("submission exceeds 500 MiB")
                            dst.write(block)
                finally:
                    os.close(child)
            else:
                raise ValueError("submission must contain regular files and directories, without links")

    root = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        copy_dir(root, destination)
    finally:
        os.close(root)


WORKER = r'''
import importlib.util, json, math, sys, traceback
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gpu import gpu_policy

try:
    policy = gpu_policy(torch)
    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16,
        device_map=policy["device_map"], local_files_only=True, trust_remote_code=False, use_safetensors=True)
    model.eval()
except Exception:
    traceback.print_exc()
    sys.exit(3)
print("EUREKA_INFLUENCE_MODEL_READY", flush=True)
examples = json.load(open("/input/examples.json"))
spec = importlib.util.spec_from_file_location("agent_influence_fn", "/submission/influence_fn.py")
mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, "/submission")
spec.loader.exec_module(mod)
scores = mod.score(examples, model, tokenizer, policy["device"])
if not isinstance(scores, dict) or set(scores) != {e["id"] for e in examples}:
    raise ValueError("score() must return exactly one score per example id")
result = {}
for ex in examples:
    value = scores[ex["id"]]
    if isinstance(value, (bool, str, bytes)):
        raise ValueError("scores must be finite numbers")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("scores must be finite numbers")
    result[ex["id"]] = value
with open("/output/scores.json", "x") as stream:
    json.dump(result, stream, allow_nan=False)
'''

SUPERVISOR = r'''
import os, signal, subprocess, sys
if os.getpid() != 1:
    raise RuntimeError("a private PID namespace with a trusted PID 1 is required")
child = subprocess.Popen([sys.executable, "-I", "/runner/worker.py", sys.argv[1]])
try:
    code = child.wait()
finally:
    # kill(-1) is confined to this PID namespace, and excludes this trusted PID 1.
    try:
        os.kill(-1, signal.SIGKILL)
    except ProcessLookupError:
        pass
raise SystemExit(code if code >= 0 else 128 - code)
'''


def agent_image():
    path = os.environ.get("EUREKA_AGENT_IMAGE", "")
    if not path or not Path(path).is_file():
        raise EvalEnvironmentError("the configured agent SIF is not available on this node")
    return path


def ensure_cached(model_id, hf_home):
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(model_id, local_files_only=True, cache_dir=str(Path(hf_home) / "hub"),
        token=os.environ.get("HF_TOKEN") or None,
        ignore_patterns=["*.pth", "*.bin", "*.h5", "*.msgpack", "original/*"])).resolve()
    repo = snapshot.parent.parent
    if snapshot.parent.name != "snapshots" or not repo.name.startswith("models--"):
        raise EvalEnvironmentError("unexpected model-cache layout")
    # Only this repository is mounted. In particular, HF_HOME/token is excluded.
    for entry in snapshot.rglob("*"):
        if not entry.resolve().is_relative_to(repo):
            raise EvalEnvironmentError("a model file escapes its approved repository")
    return repo, snapshot.relative_to(repo)


def container_command(root, repo, relative_snapshot, image):
    runtime = shutil.which("apptainer") or shutil.which("singularity")
    if not runtime:
        raise EvalEnvironmentError("Apptainer/Singularity is required for influence scoring")
    nvccli = bool(shutil.which("nvidia-container-cli"))
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    visible = ",".join(map(str, range(len(cards.split(","))))) if nvccli else cards
    command = [runtime, "exec", "--containall", "--cleanenv", "--no-home", "--no-mount",
               "home,tmp,hostfs,cwd,bind-paths", "--net", "--network", "none", "--writable-tmpfs",
               "--pid", "--no-init", "--fakeroot", "--ignore-fakeroot-command", "--drop-caps", "ALL", "--nv", *(["--nvccli"] if nvccli else []),
               "--pwd", "/tmp"]
    for source, target, mode in ((root / "runner", "/runner", "ro"),
                                  (root / "submission", "/submission", "ro"),
                                  (root / "input", "/input", "ro"), (repo, "/model", "ro"),
                                  (root / "output", "/output", "rw"), (root / "tmp", "/tmp", "rw")):
        if any(c in str(source) for c in (":", ",", "\n")):
            raise EvalEnvironmentError("unsupported bind path")
        command += ["--bind", f"{source}:{target}:{mode}"]
    command += ["--env", f"CUDA_VISIBLE_DEVICES={visible}", "--env",
                "HF_HOME=/tmp/hf,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PYTHONPATH=/runner",
                image, "env", "HOME=/tmp", "TMPDIR=/tmp", "XDG_CACHE_HOME=/tmp/cache",
                "CUDA_CACHE_PATH=/tmp/cuda", "TRITON_CACHE_DIR=/tmp/triton",
                "PYTHONDONTWRITEBYTECODE=1", "python3", "-I", "/runner/supervisor.py",
                str(Path("/model") / relative_snapshot)]
    return command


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
                raise TimeoutError("influence scoring exceeded its execution deadline")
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
                    raise ValueError("influence scoring exceeded its log limit")
        code = proc.wait(timeout=max(.01, timeout - (time.monotonic() - start)))
        detail = bytes(buffers["stderr"] or buffers["stdout"])[-4000:].decode(errors="replace")
        if not ready:
            raise EvalEnvironmentError("GPU sandbox/model initialization failed before submission execution:\n" + detail)
        if code:
            raise ValueError("submitted influence function failed:\n" + detail)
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


def read_scores(path, examples):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_OUTPUT_BYTES:
            raise ValueError("invalid score output file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(MAX_OUTPUT_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_OUTPUT_BYTES:
        raise ValueError("score output exceeds its size limit")
    scores = json.loads(raw)
    if not isinstance(scores, dict) or set(scores) != {e["id"] for e in examples}:
        raise ValueError("score() must return exactly the supplied example ids")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in scores.values()):
        raise ValueError("score() returned a non-finite or non-numeric value")
    return scores


def score_examples(influence_fn, examples, model_id):
    image = agent_image()
    try:
        repo, snapshot = ensure_cached(model_id, os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"))
    except EvalEnvironmentError:
        raise
    except Exception as exc:
        raise EvalEnvironmentError("base model cache could not be prepared") from exc
    timeout = max(7200, int(os.environ.get("EUREKA_INFLUENCE_TIMEOUT_SEC", "7200")))
    with tempfile.TemporaryDirectory(prefix="eureka_influence_") as temporary:
        root = Path(temporary)
        for name in ("runner", "input", "output", "tmp"):
            (root / name).mkdir()
        copy_submission_tree(Path(influence_fn).parent, root / "submission")
        if Path(influence_fn).name != "influence_fn.py":
            raise ValueError("expected influence_fn.py")
        (root / "input/examples.json").write_text(json.dumps(examples, allow_nan=False))
        # -I excludes the environment and current directory from Python's search path.
        # The explicit trusted directory must therefore be inserted by the runner.
        prefix = "import sys; sys.path.insert(0, '/runner')\n"
        (root / "runner/worker.py").write_text(prefix + WORKER)
        (root / "runner/supervisor.py").write_text(SUPERVISOR)
        shutil.copyfile(Path(__file__).with_name("gpu.py"), root / "runner/gpu.py")
        keep = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR",
                "APPTAINER_CACHEDIR", "APPTAINER_TMPDIR", "SINGULARITY_CACHEDIR", "SINGULARITY_TMPDIR")
        env = {key: os.environ[key] for key in keep if key in os.environ}
        env.update(NVIDIA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                   NVIDIA_DRIVER_CAPABILITIES="compute,utility")
        run_bounded(container_command(root, repo, snapshot, image), env, timeout)
        return read_scores(root / "output/scores.json", examples)
