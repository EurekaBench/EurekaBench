import gc
import json
import secrets
import stat
import tempfile
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

COMMANDS = ("load_model", "load_graph", "load_circuit", "run_forward_with_steering")
VERIFIER_COMMANDS = COMMANDS + ("evaluate",)
WORKSPACE = "/workspace"

MAX_INPUT_BYTES = 500 * 1024 * 1024

def snapshot_input(workspace, path, destination):
    if not isinstance(path, str):
        raise ValueError("data_path must name a workspace json/pt file")
    rel = path[len(WORKSPACE)+1:] if path.startswith(WORKSPACE + "/") else path
    parts = rel.split("/")
    if not rel or any(part in ("", ".", "..") for part in parts) or os.path.isabs(rel):
        raise ValueError("data_path must stay inside the workspace")
    if Path(rel).suffix not in (".json", ".pt"):
        raise ValueError("data_path must end in .json or .pt")
    parent = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_INPUT_BYTES:
                raise ValueError("data_path must name a regular unlinked workspace file within 500 MiB")
            with os.fdopen(fd, "rb", closefd=False) as src, open(destination, "xb") as dst:
                remaining = MAX_INPUT_BYTES
                while block := src.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError("training input exceeds 500 MiB")
                    dst.write(block)
        finally:
            os.close(fd)
    finally:
        os.close(parent)


class Simulator:
    def __init__(self, export_dir, export_prefix, work_dir, blackbox, task, domain, steering_target="",
                 bridge_key=""):
        self.workspace = Path(export_dir).parent.resolve()
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.bridge_key = bridge_key
        self.lock = threading.Lock()
        if bridge_key:
            return
        os.environ.update(MI_OUTPUT_DIR=export_dir, MI_BLACKBOX_NAME=blackbox, MI_TASK_NAME=task,
                          MI_DOMAIN_NAME=domain)
        if steering_target:
            os.environ["MI_STEERING_TARGET"] = steering_target
        import importlib.util
        path = Path(__file__).resolve().parents[1] / "tests/src/mi/utils.py"
        spec = importlib.util.spec_from_file_location("circuit_utils", path)
        utilities = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(utilities)
        utilities.patch_transformer_lens_rope_theta()
        from backend import BasicCircuitBlackBox
        self.bb = BasicCircuitBlackBox(model_name=blackbox, output_dir=export_dir)
        self.bb.load_model()

    def to_host(self, path):
        if not isinstance(path, str):
            return path
        rel = path[len(WORKSPACE):].lstrip("/") if path == WORKSPACE or path.startswith(WORKSPACE + "/") else path
        if os.path.isabs(rel):
            raise ValueError(f"{path} is not under {WORKSPACE}")
        host = (self.workspace / rel).resolve()
        if not host.is_relative_to(self.workspace):
            raise ValueError(f"{path} is not under {WORKSPACE}")
        return str(host)

    def to_container(self, text):
        return text.replace(str(self.workspace), WORKSPACE)

    def call(self, method, **params):
        if method not in COMMANDS:
            raise ValueError("unknown command")
        try:
            with self.lock, tempfile.TemporaryDirectory(prefix="input_", dir=self.work_dir) as directory:
                for name in ("circuit_file", "steering_values_file"):
                    if name in params:
                        target = Path(directory) / (name + Path(params[name]).suffix)
                        snapshot_input(self.workspace, params[name], target)
                        params[name] = str(target)
                result = getattr(self.bb, method)(**params)
        except Exception as exc:
            raise RuntimeError(self.to_container(str(exc))) from None
        return json.loads(self.to_container(json.dumps(result, default=str)))

    def load_model(self, **params):
        return self.call("load_model", **params)

    def load_graph(self, **params):
        return self.call("load_graph", **params)

    def load_circuit(self, **params):
        return self.call("load_circuit", **params)

    def run_forward_with_steering(self, **params):
        return self.call("run_forward_with_steering", **params)

    def evaluate(self, key, inputs):
        if not isinstance(key, str) or not self.bridge_key or not secrets.compare_digest(key, self.bridge_key):
            raise ValueError("request rejected")
        expected = {"mechanisms": "/workspace/mechanisms", "steering": "/workspace/steering", "data": "/workspace/data/data.json"}
        if not isinstance(inputs, dict) or any(name not in expected or path != expected[name] for name, path in inputs.items()):
            raise ValueError("unexpected evaluation input")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        out = self.work_dir / "evaluation"
        with self.lock:
            if getattr(self, "bb", None):
                self.bb.model = None
                self.bb.graph = None
                gc.collect()
                import torch
                torch.cuda.empty_cache()
            shutil.rmtree(out, ignore_errors=True)
            command = [sys.executable, str(tests / "evaluate.py"), f"--output_dir={out}"]
            command += [f"--{name}={self.workspace / path.removeprefix('/workspace/')}" for name,path in inputs.items()]
            code = subprocess.run(command, cwd=tests, timeout=172800).returncode
            if code != 0 or not (out / "results.json").is_file():
                raise RuntimeError(f"evaluation exited with code {code}; see the simulator log")
            return json.loads((out / "results.json").read_text())
