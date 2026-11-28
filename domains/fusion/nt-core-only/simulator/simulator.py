import sys
import json
import os
import secrets
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backend

PROTOCOL = "rest"
COMMANDS = ("capabilities", "config_schema", "shapes", "geometry", "props", "simulate", "read")
VERIFIER_COMMANDS = COMMANDS + ("evaluate",)


def jax_backend():
    import jax
    import jax.numpy as jnp

    jnp.zeros(1).block_until_ready()
    if jax.default_backend() != "gpu":
        raise RuntimeError("nt-core-only requires a CUDA GPU; refusing a CPU-only simulator")
    return {"jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()]}


def Simulator(export_dir, export_prefix, work_dir, variant, bridge_key=""):
    if variant != "nt":
        raise ValueError(f"nt-core-only requires variant='nt', got {variant!r}")
    simulator = backend.ToraxSimulator(export_dir=export_dir, export_prefix=export_prefix, work_dir=work_dir, equilibria_dir=HERE / "equilibria")
    print(f"[simulator] {variant}: JAX on {jax_backend()}", flush=True)
    return VerifierBridge(simulator, export_dir, work_dir, bridge_key) if bridge_key else simulator


class VerifierBridge:
    """The key and evaluate endpoint exist only on the verifier's fresh server."""
    def __init__(self, simulator, export_dir, work_dir, key):
        self.simulator = simulator
        self.workspace = Path(export_dir).parent.resolve()
        self.work_dir = Path(work_dir)
        self.key = key

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def evaluate(self, key, inputs):
        if not isinstance(key, str) or not secrets.compare_digest(key, self.key):
            raise ValueError("request rejected")
        if not isinstance(inputs, dict) or inputs != {"mechanisms": "/workspace/mechanisms"}:
            raise ValueError("expected only /workspace/mechanisms")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        output = self.work_dir / "evaluation" / "results.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(tests / "evaluate.py"),
                   "--mechanism", str(self.workspace / "mechanisms" / "mechanism.py"),
                   "--output", str(output), "--image", os.environ["EUREKA_AGENT_IMAGE"]]
        subprocess.run(command, cwd=tests, check=True)
        return json.loads(output.read_text())
