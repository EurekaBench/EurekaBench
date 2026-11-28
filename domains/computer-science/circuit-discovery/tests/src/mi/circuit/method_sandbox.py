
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



WORKER = r"""
import importlib.util, inspect, json, os, sys, time
from pathlib import Path
from functools import partial
import torch
from torch.utils.data import DataLoader
from transformer_lens import HookedTransformer
from eap.graph import Graph
from gpu import gpu_policy
from mi_utils import patch_transformer_lens_rope_theta
from metric import logit_diff

cfg = json.load(open('/input/config.json'))
try:
    policy = gpu_policy(torch)
    cache = Path('/tmp/hf/hub')
    cache.mkdir(parents=True)
    (cache / ('models--' + cfg['model_id'].replace('/', '--'))).symlink_to('/model', target_is_directory=True)
    patch_transformer_lens_rope_theta()
    model = HookedTransformer.from_pretrained(cfg['model_id'], attn_implementation='eager',
        torch_dtype=torch.bfloat16, device=policy['device'], n_devices=policy['n_devices'], local_files_only=True)
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    graph = Graph.from_model(model, neuron_level=cfg['level']=='neuron', node_scores=cfg['level']=='node')
    rows = json.load(open('/input/train.json'))
    def collate(rows):
        clean, corrupted, labels = zip(*rows)
        return list(clean), list(corrupted), tuple(labels)
    dataloader = DataLoader(rows, batch_size=cfg['batch_size'], collate_fn=collate)
    metric = partial(logit_diff, prob=False, mean=True, loss=True)
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(3)
print('EUREKA_INFLUENCE_MODEL_READY', flush=True)
sys.path.insert(0, '/submission')
spec = importlib.util.spec_from_file_location('agent_method', '/submission/method.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
inspect.signature(module.get_scores).bind(model, graph, dataloader, metric,
    intervention=cfg['ablation'], intervention_dataloader=dataloader, optimal_ablation_path=None, quiet=False)
if module.LEVEL != cfg['level'] or ('patching' if module.ABLATION=='counterfactual' else module.ABLATION) != cfg['ablation']:
    raise ValueError('method constants changed during import')
start = time.perf_counter()
scores = module.get_scores(model, graph, dataloader, metric,
    intervention=cfg['ablation'], intervention_dataloader=dataloader, optimal_ablation_path=None, quiet=False)
if not isinstance(scores, torch.Tensor) or scores.shape != graph.scores.shape:
    raise ValueError('get_scores must return a tensor with graph.scores shape')
# Masked non-edges can remain NaN, as in Graph.from_model; every real edge is finite.
graph.scores[:] = scores.to(graph.scores.device)
for edge in graph.edges.values():
    if not torch.isfinite(torch.as_tensor(edge.score)).all():
        raise ValueError('non-finite edge importance')
if torch.cuda.is_available():
    torch.cuda.synchronize()
elapsed = time.perf_counter() - start
graph.to_json('/output/importances.json')
json.dump({'runtime_seconds': round(elapsed,3)}, open('/output/runtime.json','x'), allow_nan=False)
"""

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
        raise EvalEnvironmentError("Apptainer/Singularity is required for attribution")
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
                raise TimeoutError("attribution exceeded its execution deadline")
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
                    raise ValueError("attribution exceeded its log limit")
        code = proc.wait(timeout=max(.01, timeout - (time.monotonic() - start)))
        detail = bytes(buffers["stderr"] or buffers["stdout"])[-4000:].decode(errors="replace")
        if not ready:
            raise EvalEnvironmentError("GPU sandbox/model initialization failed before submission execution:\n" + detail)
        if code:
            raise ValueError("submitted attribution method failed:\n" + detail)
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


def read_json_output(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_SUBMISSION_BYTES:
            raise ValueError("invalid circuit output file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return json.load(stream)
    finally:
        os.close(fd)


def run_method(method_file, examples, model_id, level, ablation, batch_size=1):
    """Fresh OS process with public training inputs only; no scorer modules/data."""
    image = agent_image()
    try:
        repo, snapshot = ensure_cached(model_id, os.environ["HF_HOME"])
    except Exception as exc:
        raise EvalEnvironmentError("pinned model cache is unavailable") from exc
    # These two public metric definitions contain no dataset, targets or reference method.
    import inspect
    from MIB_circuit_track.metrics import logit_diff, get_logit_positions
    metric = "import torch\n" + inspect.getsource(get_logit_positions) + "\n" + inspect.getsource(logit_diff)
    timeout = max(7200, int(os.environ.get("EUREKA_CIRCUIT_EVAL_TIMEOUT_SEC", "7200")))
    with tempfile.TemporaryDirectory(prefix="eureka_attribution_") as d:
        root=Path(d)
        for name in ("runner", "input", "output", "tmp"):
            (root/name).mkdir()
        copy_submission_tree(Path(method_file).parent, root/"submission")
        if Path(method_file).name != "method.py":
            raise ValueError("expected method.py")
        (root/"input/train.json").write_text(json.dumps(examples, allow_nan=False))
        (root/"input/config.json").write_text(json.dumps(dict(model_id=model_id, level=level, ablation=ablation, batch_size=batch_size)))
        (root/"runner/worker.py").write_text("import sys; sys.path.insert(0, '/runner')\n" + WORKER)
        (root/"runner/supervisor.py").write_text(SUPERVISOR)
        (root/"runner/metric.py").write_text(metric)
        shutil.copyfile(Path(__file__).with_name("gpu.py"),root/"runner/gpu.py")
        shutil.copyfile(Path(__file__).parents[1]/"utils.py",root/"runner/mi_utils.py")
        keep=("PATH","HOME","USER","LOGNAME","LANG","LC_ALL","TMPDIR","APPTAINER_CACHEDIR","APPTAINER_TMPDIR","SINGULARITY_CACHEDIR","SINGULARITY_TMPDIR")
        env={k:os.environ[k] for k in keep if k in os.environ}
        env.update(NVIDIA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES","0"),NVIDIA_DRIVER_CAPABILITIES="compute,utility")
        run_bounded(container_command(root,repo,snapshot,image),env,timeout)
        return read_json_output(root/"output/importances.json"),read_json_output(root/"output/runtime.json")


def validate_circuit(path, model, graph):
    """Validate untrusted graph JSON before Graph.from_json can allocate from its cfg."""
    data=read_json_output(path)
    if not isinstance(data,dict):
        raise ValueError("circuit must be an object")
    cfg=data.get("cfg", {})
    if not isinstance(cfg,dict):
        raise ValueError("circuit cfg must be an object")
    if any(type(cfg.get(k)) is not int or cfg[k] != getattr(model.cfg,k) for k in ("n_layers","n_heads","d_model")):
        raise ValueError("circuit cfg does not match the base model")
    if cfg.get("parallel_attn_mlp",False) is not False:
        raise ValueError("parallel_attn_mlp must be false")
    nodes,edges=data.get("nodes"),data.get("edges")
    if not isinstance(nodes,dict) or set(nodes)!=set(graph.nodes) or not isinstance(edges,dict) or set(edges)!=set(graph.edges):
        raise ValueError("circuit must include the model's exact node and edge names")
    for name,value in nodes.items():
        if not isinstance(value,dict) or value.get("in_graph") is not False:
            raise ValueError("node in_graph must be false")
        # EAP uses NaN for unscored nodes/neurons; preserve that sentinel.
        if "score" in value and (isinstance(value["score"],bool) or not isinstance(value["score"],(int,float)) or math.isinf(value["score"])):
            raise ValueError("invalid node score")
        for key in ("neurons", "neurons_scores"):
            if key not in value:
                continue
            row=value[key]
            if not isinstance(row,list) or len(row)!=model.cfg.d_model:
                raise ValueError("neuron arrays must match d_model")
            if key=="neurons" and any(type(x) is not bool for x in row):
                raise ValueError("neuron membership must be boolean")
            if key=="neurons_scores" and any(isinstance(x,bool) or not isinstance(x,(int,float)) or math.isinf(x) for x in row):
                raise ValueError("invalid neuron score")
    for name,value in edges.items():
        score=value.get("score") if isinstance(value,dict) else None
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score):
            raise ValueError("every edge needs a finite score")
        if value.get("in_graph") is not False:
            raise ValueError("edge in_graph must be false")
    return data
