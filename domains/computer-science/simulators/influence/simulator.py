import importlib.util
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MODULE = "backend"
COMMANDS = ("generate", "get_logits", "finetune", "list_ckpts")
VERIFIER_COMMANDS = COMMANDS + ("evaluate", "reset")
WORKSPACE = "/workspace"
MAX_INPUT_BYTES = 500 * 1024 * 1024


def snapshot_input(workspace, path, destination):
    if not isinstance(path, str):
        raise ValueError("data_path must name a workspace json/jsonl file")
    rel = path[len(WORKSPACE)+1:] if path.startswith(WORKSPACE + "/") else path
    parts = rel.split("/")
    if not rel or any(part in ("", ".", "..") for part in parts) or os.path.isabs(rel):
        raise ValueError("data_path must stay inside the workspace")
    if Path(rel).suffix not in (".json", ".jsonl"):
        raise ValueError("data_path must end in .json or .jsonl")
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


def fixed_example_table(path):
    """Validate the original table once, before serving any agent request."""
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("the fixed example table must be a nonempty list")
    examples = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("id")) not in (int, str):
            raise ValueError("every fixed example needs a string/integer id")
        example_id = row["id"]
        if example_id in examples:
            raise ValueError("duplicate fixed example id")
        messages = row.get("messages")
        if not isinstance(messages, list) or not any(
                isinstance(message, dict) and message.get("role") == "user"
                and isinstance(message.get("content"), str) for message in messages):
            raise ValueError("every fixed example needs its original user prompt")
        examples[example_id] = messages
    return examples


class Simulator:
    def __init__(self, export_dir, export_prefix, work_dir, blackbox, task, seed, domain, bridge_key=""):
        self.workspace = Path(export_dir).parent.resolve()
        self.export_dir = export_dir
        self.work_dir = Path(work_dir).resolve()
        if self.work_dir.is_relative_to(self.workspace):
            raise ValueError("simulator work directory must be outside the agent workspace")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.bridge_key = bridge_key
        self._examples = tempfile.TemporaryDirectory(prefix="fixed_examples_", dir=self.work_dir)
        fixed_data = Path(self._examples.name) / "data.json"
        # Use the protected task original, never an agent-edited workspace copy.
        task_source = Path(os.environ.get("EUREKA_TASK_SOURCE", str(Path(__file__).resolve().parents[1])))
        trusted_environment = task_source / "environment"
        snapshot_input(trusted_environment, "data/data.json", fixed_data)
        self.fixed_examples = fixed_example_table(fixed_data)
        os.environ.update(MI_OUTPUT_DIR=export_dir, MI_DATA_FILE=str(fixed_data),
                          MI_WORKSPACE_HOST=str(self.workspace), MI_BLACKBOX_NAME=blackbox, MI_TASK_NAME=task,
                          MI_DOMAIN_NAME=domain, MI_FINETUNE_SEED=str(seed))
        spec = importlib.util.spec_from_file_location(MODULE, task_source / "simulator" / f"{MODULE}.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.lock = threading.Lock()
        self._checkpoints = tempfile.TemporaryDirectory(prefix="checkpoints_", dir=self.work_dir)
        self.bb = self.module.InfluenceBlackbox(output_dir=export_dir, checkpoint_dir=self._checkpoints.name)
        self.bb.examples = self.fixed_examples

    def to_container(self, text):
        return text.replace(str(self.workspace), WORKSPACE).replace(str(self.work_dir), "<private-service>")

    def call(self, method, **params):
        if method not in COMMANDS:
            raise ValueError("unknown command")
        try:
            with self.lock:
                if method == "finetune":
                    path = params.get("data_path")
                    with tempfile.TemporaryDirectory(prefix="training_input_", dir=self.work_dir) as directory:
                        target = Path(directory) / ("data" + Path(path or "").suffix)
                        snapshot_input(self.workspace, path, target)
                        params["data_path"] = str(target)
                        result = self.bb.finetune(**params)
                else:
                    result = getattr(self.bb, method)(**params)
        except Exception as exc:
            raise RuntimeError(self.to_container(str(exc))) from None
        return json.loads(self.to_container(json.dumps(result, default=str)))

    def generate(self, **params):
        return self.call("generate", **params)

    def get_logits(self, **params):
        return self.call("get_logits", **params)

    def finetune(self, **params):
        return self.call("finetune", **params)

    def list_ckpts(self, **params):
        return self.call("list_ckpts", **params)

    def check(self, key):
        if not isinstance(key, str) or not self.bridge_key or not secrets.compare_digest(key, self.bridge_key):
            raise ValueError("request rejected")

    def reset(self, key):
        self.check(key)
        with self.lock:
            self.bb.clear_loaded()
            self.bb.clear_base()
            self._checkpoints.cleanup()
            self._checkpoints = tempfile.TemporaryDirectory(prefix="checkpoints_", dir=self.work_dir)
            self.bb = self.module.InfluenceBlackbox(output_dir=self.export_dir, checkpoint_dir=self._checkpoints.name)
            self.bb.examples = self.fixed_examples
        return "reset"

    def evaluate(self, key, inputs):
        self.check(key)
        expected = {"mechanism": "/workspace/mechanism", "training": "/workspace/training", "data": "/workspace/data/data.json"}
        if not isinstance(inputs, dict) or any(name not in expected or path != expected[name] for name, path in inputs.items()):
            raise ValueError("unexpected evaluation input")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        out = self.work_dir / "evaluation"
        with self.lock:
            self.bb.clear_loaded()
            self.bb.clear_base()
            shutil.rmtree(out, ignore_errors=True)
            command = [sys.executable, str(tests / "evaluate.py"), f"--output_dir={out}"]
            command += [f"--{name}={self.workspace / path.removeprefix('/workspace/')}" for name, path in inputs.items()]
            code = subprocess.run(command, cwd=tests, timeout=172800).returncode
            if code != 0 or not (out / "results.json").is_file():
                raise RuntimeError(f"evaluation exited with code {code}; see the simulator log")
            return json.loads((out / "results.json").read_text())
