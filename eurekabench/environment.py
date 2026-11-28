import asyncio
import importlib.util
import inspect
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

from harbor.environments.singularity.singularity import SingularityEnvironment

from eurekabench import proxy
from eurekabench.launch import codex_catalog_path, simulator_directory, snapshot_simulator

PACKAGE = Path(__file__).resolve().parent
WORKSPACE = "/workspace"
CLI_URL_LINE = re.compile(r'^SERVER_URL = os\.environ\.get\("BB_SERVER_URL", "http://127\.0\.0\.1:\d+"\)$', re.M)
CLI_PORT_LINE = re.compile(r"^PORT = \d+$", re.M)
SIMULATOR_START_SEC = 1800
EXEC_TIMEOUT_SEC = 7 * 24 * 3600
AGENT_WORKSPACE = (("AGENTS.md", "CLAUDE.md", "bb_cli.py"), ("observations", "tmp"))
SIMULATOR_MODULES = {"c302": "c302", "tribe": "tribev2", "dreams": "globus_sdk", "torax": "torax",
                     "aimnet2": "pysisyphus"}



def simulator_enabled(settings, *, verifier=False, judge_mode=False, judge_with_simulator=True):
    served = settings.get("verifier_served", settings.get("served", True)) if verifier else settings.get("served", True)
    return bool(served and (not judge_mode or judge_with_simulator))


def container_runtime_env(gpu):
    # --cleanenv alone does not suppress APPTAINER_BIND or APPTAINERENV_*.
    # Only these host-side launcher settings may reach the container runtime.
    permitted = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
                 "APPTAINER_CACHEDIR", "APPTAINER_TMPDIR", "SINGULARITY_CACHEDIR", "SINGULARITY_TMPDIR")
    env = {key: os.environ[key] for key in permitted if key in os.environ}
    env.update(APPTAINER_NV="1", NVIDIA_VISIBLE_DEVICES=str(gpu), NVIDIA_DRIVER_CAPABILITIES="compute,utility")
    if shutil.which("nvidia-container-cli"):
        env["APPTAINER_NVCCLI"] = "1"
    return env


def relay_stream(left, right):
    """Relay a full synchronous evaluation RPC; EOF still cancels immediately."""
    import select
    peers = {left: right, right: left}
    while peers:
        ready, _, _ = select.select(list(peers), [], [], EXEC_TIMEOUT_SEC)
        if not ready:
            return
        for source in ready:
            data = source.recv(65536)
            target = peers[source]
            if data:
                target.sendall(data)
            else:
                target.shutdown(socket.SHUT_WR)
                del peers[source]


def unix_bridge(path, port):
    """Expose one localhost service through one session-owned filesystem socket."""
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=600) as target:
                    relay_stream(self.request, target)
            except (OSError, ValueError):
                return

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    server = Server(str(path), Handler)
    Path(path).chmod(0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# Executed inside the isolated container. There is no external interface or
# default route. Each listener can reach exactly one host-side, filtered service.
CONTAINER_BRIDGES = f'EXEC_TIMEOUT_SEC = {EXEC_TIMEOUT_SEC}\n' + r'''
import json, socket, socketserver, threading, select
def bridge_stream(left, right):
    peers = {left: right, right: left}
    while peers:
        ready, _, _ = select.select(list(peers), [], [], EXEC_TIMEOUT_SEC)
        if not ready:
            return
        for source in ready:
            data = source.recv(65536)
            target = peers[source]
            if data:
                target.sendall(data)
            else:
                target.shutdown(socket.SHUT_WR)
                del peers[source]
def launch_bridge(port):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as target:
                    target.connect('/bridge/endpoint_' + str(port) + '.sock')
                    bridge_stream(self.request, target)
            except (OSError, ValueError):
                return
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    server = Server(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
for port in json.load(open('/bridge/ports.json')):
    launch_bridge(port)
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ping(url):
    request = urllib.request.Request(url, data=b'{"method": "__ping__", "params": {}}',
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return bool(json.loads(response.read()).get("success"))
    except Exception:
        return False


def simulator_hosts(url):
    request = urllib.request.Request(url, data=b'{"method": "__hosts__", "params": {}}',
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    if not reply.get("success"):
        raise RuntimeError(f"the simulator could not name its hosts: {reply.get('error')}")
    return [str(host) for host in reply.get("result") or []]


def empty(directory):
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def collect(source, target, limit_mb):
    target.mkdir(parents=True, exist_ok=True)
    files = [p for p in source.rglob("*") if p.is_file() and not p.is_symlink()
             and "__pycache__" not in p.parts and p.suffix != ".pyc"] if source.is_dir() else []
    total = sum(p.stat().st_size for p in files)
    if limit_mb is not None and total > limit_mb * 1024 * 1024:
        limit = limit_mb * 1024 * 1024
        listing = "\n".join(f"{p.relative_to(source)}\t{p.stat().st_size} bytes" for p in sorted(files))
        (target / "SIZE_LIMIT_EXCEEDED.txt").write_text(
            f"{source.name}/ holds {total} bytes, exceeding the {limit_mb} MB limit ({limit} bytes); "
            f"contents were not downloaded and the run scores 0.\n\n{listing}\n")
        return
    for p in files:
        (target / p.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target / p.relative_to(source))


def mountinfo_leaks(text, private, allowed, identities=None):
    """Exempt only the exact persistent-log bind, never its parent mount."""
    leaked = set()
    verified, seen = {}, set()
    if identities is not None:
        if set(identities) != set(allowed):
            raise RuntimeError("every persistent log mount requires an identity")
        for target, expected in identities.items():
            try:
                info = Path(target).stat(follow_symlinks=False)
            except OSError as exc:
                raise RuntimeError("persistent log target is inaccessible") from exc
            if (info.st_dev, info.st_ino) != tuple(expected):
                raise RuntimeError("persistent log target identity does not match")
            verified[target] = f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        def decode(value):
            for escaped, literal in ((r"\040", " "), (r"\011", "\t"),
                                     (r"\012", "\n"), (r"\134", "\\")):
                value = value.replace(escaped, literal)
            return value
        root, target = decode(fields[3]), decode(fields[4])
        if identities is not None and target in verified:
            if fields[2] != verified[target]:
                raise RuntimeError("persistent log mount device does not match")
            seen.add(target)
            continue
        if identities is None and allowed.get(target) == root:
            continue
        for index, path in enumerate(private):
            if path in decode(line):
                leaked.add(index)
    if identities is not None and seen != set(verified):
        raise RuntimeError("persistent log target is absent from mountinfo")
    return sorted(leaked)


class Sandbox(SingularityEnvironment):
    def __init__(self, *args, sif_dir, agent, model, proxy_port, judges, judge_effort, gpu, gpu_type="H100", rejudge="",
                 venvs_dir="", agent_timeout_sec=None, judge_mode=False, judge_with_simulator=True, **kwargs):
        self.judge_mode = bool(judge_mode)
        self.judge_service = None
        self.sif_dir = Path(sif_dir)
        self.venvs_dir = Path(venvs_dir) if venvs_dir else None
        environment_dir = Path(kwargs["environment_dir"] if "environment_dir" in kwargs else args[0])
        self.task_dir = environment_dir.parent
        self.is_verifier = environment_dir.name == "tests"
        config = tomllib.loads((self.task_dir / "task.toml").read_text())
        self.metadata = config["metadata"]
        self.agent_timeout_sec = config["agent"]["timeout_sec"]
        if agent_timeout_sec is not None:
            self.agent_timeout_sec = int(agent_timeout_sec)
            if self.agent_timeout_sec <= 0:
                raise ValueError("agent_timeout_sec must be positive")
        self.stages = self.metadata.get("stages") or [{"name": "agent", "timeout_sec": self.agent_timeout_sec}]
        if agent_timeout_sec is not None and self.metadata.get("stages"):
            raise ValueError("a runtime timeout override is only supported for single-stage tasks")
        self.stage = 0
        self.stage_text = ""
        self.artifacts = [Path(path).relative_to(WORKSPACE) for path in config.get("artifacts", [])]
        tempfile.tempdir = "/tmp"
        super().__init__(*args, **kwargs)
        self.gpu = str(gpu)
        self.gpu_count = len(self.gpu.split(","))
        self.gpu_type = str(gpu_type)
        self.agent = agent
        self.model = model
        self.proxy_port = int(proxy_port)
        self.judges = [entry.split(":", 1) for entry in judges.split(",")]
        self.judge_effort = judge_effort
        self.rejudge = rejudge
        self.simulator_dir = simulator_directory(self.task_dir, self.metadata["simulator"])
        self.simulator_family = self.metadata["simulator"]["name"].split("-")[0]
        self.served = simulator_enabled(self.metadata["simulator"], verifier=self.is_verifier,
                                        judge_mode=self.judge_mode, judge_with_simulator=judge_with_simulator)
        self.workspace_dirs = list(self.metadata["simulator"].get("workspace_dirs", []))
        self.records = self.metadata["simulator"].get("records", "")
        self.hidden_paths = list(self.metadata.get("agent_hidden_paths", []))
        self.simulator_url = ""
        self.bridge_key = secrets.token_hex(16)
        self.session = None
        self.simulator = None
        self.proxies = []
        self.relocated_artifacts = []
        self.bridges = []
        self.strict_network = bool(self.metadata.get("strict_network", False))

    @property
    def _docker_image(self):
        if self.is_verifier and self.metadata.get("verifier_image"):
            return str(self.sif_dir / self.metadata["verifier_image"])
        return str(self.sif_dir / self.task_env_config.docker_image)

    def _resolve_workdir(self):
        return self.task_env_config.workdir

    async def _upload_environment_dir_after_start(self):
        pass

    async def start(self, force_build):
        self.prepare_session()
        if self.served:
            await asyncio.to_thread(self.start_simulator)
        self.start_proxies()
        await super().start(force_build)
        if not self.is_verifier and self.hidden_paths:
            # Remove these entries only in the container's writable tmpfs layer.
            # Empty bind mounts hide contents but still disclose directory names.
            await self.exec("rm -rf -- " + " ".join(shlex.quote(path) for path in self.hidden_paths))
        await self.verify_isolation()

    async def _start_server(self):
        launch = {"APPTAINER_NV": "1", "NVIDIA_VISIBLE_DEVICES": self.gpu,
                  "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"}
        if shutil.which("nvidia-container-cli"):
            launch["APPTAINER_NVCCLI"] = "1"
        saved = {key: os.environ.get(key) for key in launch}
        os.environ.update(launch)
        try:
            if self.strict_network:
                await self._start_isolated_server()
            else:
                await super()._start_server()
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    async def _close_server_transport(self):
        process = getattr(self, "_server_process", None)
        if process is not None:
            # Harbor 0.23 cancels the stdout reader without closing its pipe.
            # A reaped process can still have a paused pipe transport, which
            # must be closed before asyncio.run closes the event loop.
            process._transport.close()
            await asyncio.sleep(0)

    async def _cleanup_server_resources(self):
        try:
            await super()._cleanup_server_resources()
        finally:
            await self._close_server_transport()

    async def _start_isolated_server(self):
        "Run Harbor's executor over UDS, with a kernel-isolated network."
        import httpx
        await self._cleanup_server_resources()
        self.prepare_bridges()
        self._staging_dir = Path(tempfile.mkdtemp(prefix="eureka_exec_", dir=self.session))
        self._server_port = 1  # HTTP URLs are transported through the Unix socket.
        source = Path(inspect.getfile(SingularityEnvironment)).parent / "server.py"
        text = source.read_text()
        before = '        host="127.0.0.1",\n        port=args.port,'
        if text.count(before) != 1:
            raise RuntimeError("Harbor executor changed: review the isolated UDS bootstrap")
        text = text.replace(before, '        uds="/bridge/exec.sock",', 1)
        insertion = '\nif __name__ == "__main__":\n'
        if text.count(insertion) != 1:
            raise RuntimeError("Harbor executor entry point changed: review isolated bootstrap")
        text = text.replace(insertion, "\n" + CONTAINER_BRIDGES + insertion, 1)
        (self._staging_dir / "_hbexec.py").write_text(text)
        bridge_dir = self.session / "bridge"
        (bridge_dir / "exec.sock").unlink(missing_ok=True)
        mounts = ["-B", f"{self._staging_dir}:/staging", "-B", f"{bridge_dir}:/bridge"]
        self.validate_mounts()
        for mount in self._mounts:
            mounts.extend(["-B", f"{mount['source']}:{mount['target']}"])
        command = ["singularity", "exec", "--cleanenv", "--no-mount", "home,tmp,bind-paths,cwd,hostfs",
                   "--pwd", self._workdir, "--writable-tmpfs", "--fakeroot", "--containall", "--pid",
                   "--net", "--network", "none", *mounts, str(self._sif_path),
                   "/opt/harbor-server/bin/python3", "/staging/_hbexec.py", "--port", "1",
                   "--workdir", self._workdir]
        self._server_process = await asyncio.create_subprocess_exec(
            *command, cwd=str(self.session), env=container_runtime_env(self.gpu),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        self._stream_task = asyncio.create_task(self._stream_server_output())
        self._http_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(bridge_dir / "exec.sock")), timeout=30.0)
        for _ in range(60):
            if self._server_process.returncode is not None:
                await self._stream_task
                break
            try:
                response = await self._http_client.get("http://localhost:1/health")
                if response.status_code == 200:
                    if self._memory_limit_bytes is not None:
                        self._memory_watchdog_task = asyncio.create_task(self._memory_watchdog())
                    return
            except httpx.RequestError:
                pass
            await asyncio.sleep(1)
        raise RuntimeError("strict network sandbox did not start; see trial.log; host-network fallback is forbidden")

    def prepare_bridges(self):
        for server in self.bridges:
            server.shutdown()
            server.server_close()
        self.bridges = []
        directory = self.session / "bridge"
        directory.mkdir(mode=0o700, exist_ok=True)
        for path in directory.glob("endpoint_*.sock"):
            path.unlink()
        ports = {server.server_address[1] for server in self.proxies}
        if self.judge_service is not None:
            ports.add(self.judge_service.port)
        if self.simulator_url:
            ports.add(urllib.parse.urlsplit(self.simulator_url).port)
        for port in sorted(ports):
            self.bridges.append(unix_bridge(directory / f"endpoint_{port}.sock", port))
        (directory / "ports.json").write_text(json.dumps(sorted(ports)))

    async def verify_isolation(self):
        private = [str(Path.home()), str(PACKAGE.parent), str(self.task_dir), str(self.sif_dir.parent)]
        checks = [f"test -e {shlex.quote(path)} && echo LEAK_PATH_{index}"
                  for index, path in enumerate(private)]
        allowed = {mount["target"]: str(Path(mount["source"])) for mount in self._mounts
                   if self.persistent_log_mount(mount)}
        identities = {}
        for target, source in allowed.items():
            info = Path(source).stat(follow_symlinks=False)
            identities[target] = (info.st_dev, info.st_ino)
        probe = ("import os\nfrom pathlib import Path\n" + inspect.getsource(mountinfo_leaks)
                 + f"\nfor index in mountinfo_leaks(Path('/proc/self/mountinfo').read_text(), {private!r}, {allowed!r}, {identities!r}):\n"
                   "    print('LEAK_MOUNT_' + str(index))\n")
        checks.append("python3 -c " + shlex.quote(probe) + " || echo LEAK_MOUNT_PROBE")
        module = SIMULATOR_MODULES.get(self.simulator_family)
        if module:
            checks.append(f"python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec(\"{module}\") "
                          "is not None)' || echo LEAK_SIMULATOR")
        checks.append("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null"
                      f" | awk -v want={shlex.quote(self.gpu_type)} -v count={self.gpu_count}"
                      " '{n++} index($0, want) {h++} END {if (n != count || h != count) print \"LEAK_GPU\"}'")
        if self.strict_network:
            namespace = os.readlink("/proc/self/ns/net")
            code = ("import os,socket,pathlib; "
                    f"assert os.readlink('/proc/self/ns/net') != {namespace!r}; "
                    # Apptainer may bind the host's /sys; netlink uses this
                    # process's actual network namespace instead of that view.
                    "assert {name for _, name in socket.if_nameindex()} == {'lo'}; "
                    "s=socket.socket(); s.settimeout(2); "
                    "assert s.connect_ex(('1.1.1.1',443)) != 0; s.close()")
            checks.append(f"python3 -c {shlex.quote(code)} || echo LEAK_NETWORK")
        if not self.is_verifier:
            stage = self.stages[self.stage]
            allowed = list(dict.fromkeys([*AGENT_WORKSPACE[0], self.written_dir(self.stage), *AGENT_WORKSPACE[1],
                                          *self.workspace_dirs,
                                          *(p.name for p in (self.task_dir / "environment").iterdir()),
                                          *(Path(entry["to"]).parts[0] for entry in stage.get("carry", [])),
                                          *(["data"] if stage.get("data") else [])]))
            checks.append(f"for e in $(ls -A {WORKSPACE}); do case $e in {'|'.join(allowed)}) ;; "
                          "*) echo LEAK_WORKSPACE_$e ;; esac; done")
            for index, path in enumerate(self.hidden_paths):
                checks.append(f"test ! -e {shlex.quote(path)} && test ! -L {shlex.quote(path)} "
                              f"|| echo LEAK_HIDDEN_{index}")
        checks.append("echo PROBE_DONE")
        result = await self.exec("; ".join(checks))
        output = (result.stdout or "") + (result.stderr or "")
        leaks = sorted({word for word in output.split() if word.startswith("LEAK_")})
        if "PROBE_DONE" not in output or leaks:
            raise RuntimeError(f"the sandbox is not isolated ({', '.join(leaks) or 'the probe did not finish'}); "
                               f"the private paths checked were {private}")

    def prepare_session(self):
        self.session = Path(tempfile.mkdtemp(prefix="eureka_"))
        workspace = self.session / "workspace"
        workspace.mkdir()
        self.fill_workspace(0)
        if self.rejudge and self.is_verifier:
            shutil.copy(Path(self.rejudge) / "verifier" / "eval_results.json", workspace / "eval_results.json")
        elif self.rejudge and len(self.stages) > 1:
            for rel in self.artifacts:
                earlier = Path(self.rejudge) / "artifacts" / "workspace" / rel
                if earlier.is_dir():
                    shutil.copytree(earlier, self.session / "handed" / rel)
        elif self.rejudge:
            shutil.copytree(Path(self.rejudge) / "artifacts" / "workspace" / self.written_dir(0),
                            workspace / self.written_dir(0), dirs_exist_ok=True)
        blocked = self.metadata["blocked_hosts"]
        (self.session / "hosts").write_text("127.0.0.1\tlocalhost\n127.0.0.1\tsandbox\n"
                                            + "".join(f"0.0.0.0\t{host}\n" for host in blocked))
        permissions = ({"deny": ["WebSearch", "WebFetch"]} if self.is_verifier or self.judge_mode else
                       {"allow": ["WebSearch", "WebFetch"], "deny": [f"WebFetch(domain:{host})" for host in blocked]})
        (self.session / "claude-settings.json").write_text(json.dumps({"permissions": permissions}))
        (self.session / "home").mkdir()
        (self.session / "tmp").mkdir()
        shutil.copy(codex_catalog_path(), self.session / "home" / "codex_models.json")
        binds = {"workspace": WORKSPACE, "tmp": "/tmp", "home": "/root", "hosts": "/etc/hosts",
                 "claude-settings.json": "/etc/claude-code/managed-settings.json"}
        if self.is_verifier:
            shutil.copytree(self.environment_dir, self.session / "tests")
            (self.session / "eurekabench").mkdir()
            for name in ("verify.py", "judge_service.py"):
                shutil.copy(PACKAGE / name, self.session / "eurekabench" / name)
            binds.update(tests="/tests", eurekabench="/opt/eurekabench")
            record = self.trial_paths.trial_dir / self.records if self.records else None
            if record is not None and record.is_file():
                shutil.copy(record, self.session / "tests" / self.records)
        self.prepare_trial_mounts()
        for name, target in binds.items():
            self._mounts.append({"type": "bind", "source": str(self.session / name), "target": target})
        self.validate_mounts()

    def persistent_log_mount(self, mount):
        target = mount.get("target")
        permitted = {"/logs/agent": "agent"}
        if getattr(self, "is_verifier", False):
            permitted["/logs/verifier"] = "verifier"
        if target not in permitted or not hasattr(self, "trial_paths"):
            return False
        expected = self.trial_paths.trial_dir.resolve() / permitted[target]
        source = Path(mount["source"])
        return (source == expected and expected.is_dir() and not expected.is_symlink()
                and expected.resolve() == expected)

    def validate_mount_targets(self):
        targets = [PurePosixPath("/staging"), PurePosixPath("/bridge")]
        for mount in self._mounts:
            if mount.get("type") != "bind":
                raise RuntimeError("strict isolation permits only explicit bind mounts")
            target = PurePosixPath(mount["target"])
            if any(char in str(mount[key]) for key in ("source", "target") for char in (":", ",", "\n", "\r")):
                raise RuntimeError("strict isolation refuses mount option delimiters")
            if (not target.is_absolute() or str(target) != mount["target"] or ".." in target.parts
                    or str(target) == "/logs"
                    or any(target == other or target in other.parents or other in target.parents
                           for other in targets)):
                raise RuntimeError("strict isolation refuses overlapping or noncanonical mount targets")
            targets.append(target)

    def validate_mounts(self):
        self.validate_mount_targets()
        for mount in self._mounts:
            source = Path(mount["source"])
            if not source.resolve().is_relative_to(self.session.resolve()) and not self.persistent_log_mount(mount):
                raise RuntimeError("strict isolation refuses a bind outside the fresh session")

    def prepare_trial_mounts(self):
        self.validate_mount_targets()
        trial = self.trial_paths.trial_dir.resolve()
        self.relocated_artifacts = []
        for mount in self._mounts:
            source, target = Path(mount["source"]), mount.get("target")
            if mount.get("type") != "bind":
                raise RuntimeError("strict isolation permits only explicit bind mounts")
            if self.persistent_log_mount(mount):
                continue
            if not self.is_verifier and source == trial / "verifier" and target == "/logs/verifier":
                if source.is_symlink() or not source.is_dir():
                    raise RuntimeError("verifier log directory must be a real directory")
                hidden = self.session / "logs" / "verifier"
                hidden.mkdir(parents=True)
                mount["source"] = str(hidden)
            elif (target == "/logs/artifacts" and source.is_relative_to(trial / "artifacts")
                  and source.resolve() == source and source.is_dir()):
                hidden = self.session / "logs" / "artifacts"
                hidden.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source, hidden)
                self.relocated_artifacts.append((source, hidden))
                source.mkdir()  # Keep the user-visible output path a real directory throughout.
                mount["source"] = str(hidden)
            elif not source.resolve().is_relative_to(self.session.resolve()):
                raise RuntimeError("strict isolation refuses a bind outside the fresh session")

    def restore_artifact_mounts(self):
        for source, hidden in self.relocated_artifacts:
            if (source.is_symlink() or source.resolve() != source
                    or any(path.is_symlink() for path in source.rglob("*"))):
                raise RuntimeError("refusing to export artifacts through a symlink; session preserved")
            collect(hidden, source, None)
        self.relocated_artifacts = []

    def written_dir(self, index):
        deliverables = self.metadata["deliverables"] if index == 0 else self.stages[index]["deliverables"]
        return Path(deliverables[0]).parts[0]

    def fill_workspace(self, index):
        workspace = self.session / "workspace"
        stage = self.stages[index]
        build_files = {"image.def", "verifier.def", "Dockerfile"}
        shutil.copytree(self.task_dir / "environment", workspace, dirs_exist_ok=True,
                        ignore=lambda directory, names: set(names) & build_files
                        if Path(directory) == self.task_dir / "environment" else set())
        if stage.get("data"):
            (workspace / "data").mkdir(exist_ok=True)
            shutil.copy(self.task_dir / stage["data"], workspace / "data" / "data.json")
        if self.served:
            shutil.copy(simulator_directory(self.task_dir, self.metadata["simulator"], client=True) / "bb_cli.py", workspace / "bb_cli.py")
        for name in (self.written_dir(index), "observations", "tmp/hf", *self.workspace_dirs):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        for entry in stage.get("carry", []):
            source = next((self.session / "handed" / path for path in entry["from"]
                           if (self.session / "handed" / path).exists()), None)
            if source is None:
                continue
            if source.is_dir():
                shutil.copytree(source, workspace / entry["to"], dirs_exist_ok=True)
            else:
                (workspace / entry["to"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, workspace / entry["to"])
        if self.agent == "claude-code" and not self.is_verifier:
            shutil.copy(workspace / "AGENTS.md", workspace / "CLAUDE.md")

    def render_stage(self, index):
        stage = self.stages[index]
        text, files = (self.task_dir / stage["instruction"]).read_text(), {}
        if stage.get("render"):
            spec = importlib.util.spec_from_file_location("stage_render", self.task_dir / stage["render"])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            text, files = module.render(text, self.session / "handed")
        return text, files

    def stage_instruction(self, index):
        stage = self.stages[index]
        text = self.stage_text
        if stage.get("listing"):
            lines = [f"  - `{WORKSPACE}/{entry['to']}`: {entry['note']}" for entry in stage["carry"]
                     if (self.session / "workspace" / entry["to"]).exists()]
            text = text.replace(stage["listing"], "\n".join(lines))
        return text

    @property
    def stage_timeout_sec(self):
        return self.stages[self.stage]["timeout_sec"]

    async def begin_stage(self, index):
        needs = self.stages[index].get("needs")
        if needs and not (self.session / "handed" / needs).is_file():
            return False
        try:
            self.stage_text, files = self.render_stage(index)
        except Exception as exc:
            print(f"[sandbox] stage {self.stages[index]['name']} cannot start: {type(exc).__name__}: {exc}",
                  flush=True)
            return False
        self.stage = index
        await super().stop(delete=False)
        await asyncio.to_thread(self.stop_simulator)
        for name in ("workspace", "tmp", "home"):
            empty(self.session / name)
        shutil.copy(codex_catalog_path(), self.session / "home" / "codex_models.json")
        self.fill_workspace(index)
        for rel, content in files.items():
            (self.session / "workspace" / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.session / "workspace" / rel).write_text(content)
        if self.served:
            await asyncio.to_thread(self.start_simulator)
        await super().start(force_build=False)
        await self.verify_isolation()
        return True

    def end_stage(self):
        stage = self.stages[self.stage]
        written = self.written_dir(self.stage)
        collect(self.session / "workspace" / written, self.session / "handed" / stage.get("collect", written),
                self.metadata["mechanisms_max_mb"] if self.stage == 0 else stage.get("max_mb"))
        logs = self.trial_paths.agent_dir
        names = {entry["name"] for entry in self.stages}
        (logs / stage["name"]).mkdir(parents=True, exist_ok=True)
        for path in [p for p in logs.iterdir() if p.name not in names]:
            shutil.move(path, logs / stage["name"] / path.name)

    def simulator_python(self):
        if self.venvs_dir is not None:
            own = self.venvs_dir / self.simulator_family / "bin" / "python"
            if own.is_file():
                return str(own)
        return sys.executable

    def simulator_settings(self):
        settings = dict(self.metadata["simulator"])
        if self.is_verifier and "verifier_args" in settings:
            settings["args"] = settings["verifier_args"]
        if self.is_verifier:
            settings["verifier"] = True
            settings["bridge_key"] = self.bridge_key
        elif self.records:
            settings["args"] = dict(settings.get("args", {}),
                                    record_path=str(self.trial_paths.trial_dir / self.records))
        if not self.is_verifier and self.stage:
            settings["args"] = dict(settings.get("args", {}), **self.stages[self.stage].get("simulator", {}))
        return settings

    def start_simulator(self):
        runtime_source = self.session / "simulator_source"
        if not runtime_source.exists():
            snapshot_simulator(self.task_dir, self.metadata["simulator"], runtime_source)
        port = free_port()
        role = "verifier" if self.is_verifier else "agent"
        suffix = f"_{self.stages[self.stage]['name']}" if self.stage else ""
        log_path = self.trial_paths.trial_dir / f"simulator_{role}{suffix}.log"
        env = dict(os.environ, EUREKA_SESSION=str(self.session),
                   EUREKA_TASK_SOURCE=str(runtime_source),
                   EUREKA_SIMULATOR_SOURCE=str(runtime_source / "simulator"),
                   EUREKA_AGENT_IMAGE=str(self.sif_dir / self.task_env_config.docker_image))
        # Device and mutable scientific caches are scoped to this fresh trial.
        env.update(CUDA_VISIBLE_DEVICES=self.gpu, PYTHONDONTWRITEBYTECODE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   XDG_CACHE_HOME=str(self.session / "simulator_cache"),
                   JAX_COMPILATION_CACHE_DIR=str(self.session / "simulator_cache" / "jax"),
                   CUDA_CACHE_PATH=str(self.session / "simulator_cache" / "cuda"))
        with open(log_path, "w") as log:
            self.simulator = subprocess.Popen(
                [self.simulator_python(), str(PACKAGE / "simulator_server.py"),
                 "--simulator", str(runtime_source / "simulator/simulator.py"), "--port", str(port),
                 "--settings", json.dumps(self.simulator_settings()),
                 "--export_dir", str(self.session / "workspace" / "observations"),
                 "--export_prefix", f"{WORKSPACE}/observations",
                 "--work_dir", tempfile.mkdtemp(prefix="simulator_", dir=self.session)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        url = f"http://127.0.0.1:{port}"
        self.simulator_runtime_path = self.trial_paths.trial_dir / f"simulator_{role}{suffix}.runtime.json"
        self.simulator_runtime = {"pid": self.simulator.pid, "url": url, "role": role,
                                  "session": str(self.session), "started_at": time.time()}
        self.publish_simulator_runtime("starting")
        deadline = time.time() + SIMULATOR_START_SEC
        while not ping(url):
            if self.simulator.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"the simulator did not start; see {log_path}")
            time.sleep(3)
        self.simulator_url = url
        self.publish_simulator_runtime("ready")
        if not self.is_verifier:
            for host in simulator_hosts(url):
                if host not in self.metadata["blocked_hosts"]:
                    self.metadata["blocked_hosts"].append(host)
                    with open(self.session / "hosts", "a") as f:
                        f.write(f"0.0.0.0\t{host}\n")
        cli = self.session / "workspace" / "bb_cli.py"
        text = cli.read_text()
        if CLI_URL_LINE.search(text):
            cli.write_text(CLI_URL_LINE.sub(f'SERVER_URL = "{url}"', text, count=1))
        elif CLI_PORT_LINE.search(text):
            cli.write_text(CLI_PORT_LINE.sub(f"PORT = {port}", text, count=1))
        else:
            raise RuntimeError(f"{cli} carries no SERVER_URL or PORT line to point at the simulator")

    def start_proxies(self):
        # nvccli renumbers the selected cards from 0; plain --nv keeps the job's own numbering.
        visible = ",".join(map(str, range(self.gpu_count))) if shutil.which("nvidia-container-cli") else self.gpu
        env = {"APPTAINER_CONTAINER": "/srv/image.sif", "SINGULARITY_CONTAINER": "/srv/image.sif",
               "EUREKA_AUTH_MODE": os.environ.get("EUREKA_AUTH_MODE", "api"),
               "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": "/tmp",
               "HOME": "/root", "CODEX_HOME": "/root/.codex", "CLAUDE_CONFIG_DIR": "/root/.claude",
               "XDG_CACHE_HOME": "/root/.cache", "XDG_CONFIG_HOME": "/root/.config",
               "XDG_DATA_HOME": "/root/.local/share", "HF_HOME": f"{WORKSPACE}/tmp/hf",
               "PIP_CACHE_DIR": f"{WORKSPACE}/tmp/pip", "TORCH_HOME": f"{WORKSPACE}/tmp/torch",
               "TRITON_CACHE_DIR": f"{WORKSPACE}/tmp/triton", "CUDA_CACHE_PATH": f"{WORKSPACE}/tmp/cuda",
               "JAX_COMPILATION_CACHE_DIR": f"{WORKSPACE}/tmp/jax", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
               "NVIDIA_VISIBLE_DEVICES": self.gpu, "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
               "CUDA_VISIBLE_DEVICES": visible}
        if self.is_verifier:
            from eurekabench.judge_service import JudgeService
            self.judge_service = JudgeService(self)
            judges = [{"agent": agent, "model": model} for agent, model in self.judges]
            env["EUREKA_JUDGE_SERVICE_URL"] = self.judge_service.url
            env["EUREKA_JUDGE_SERVICE_KEY"] = self.judge_service.key
            env["EUREKA_JUDGES"] = json.dumps(judges)
            env["EUREKA_JUDGE_EFFORT"] = self.judge_effort
            env["EUREKA_DELIVERABLES"] = json.dumps(self.metadata["deliverables"])
            env["EUREKA_ARTIFACTS"] = json.dumps([str(rel) for rel in self.artifacts])
            env["EUREKA_JUDGE"] = json.dumps(self.metadata.get("judge", {}))
            if self.simulator_url:
                env["EUREKA_SIMULATOR_URL"] = self.simulator_url
                env["EUREKA_SIMULATOR_KEY"] = self.bridge_key
        elif not self.rejudge:
            self.proxies.append(proxy.start(self.proxy_port, self.agent, self.model, self.metadata["blocked_hosts"],
                                            self.metadata["source_literature"],
                                            log=self.trial_paths.trial_dir / "proxy_agent.log",
                                            vocabulary=self.metadata.get("task_vocabulary", ()),
                                            max_requests=None if self.judge_mode else self.metadata.get("max_agent_iterations"),
                                            allow_web=not self.judge_mode))
        env.update(self.metadata.get("sandbox_env", {}))
        if (not self.is_verifier and self.agent == "claude-code"
                and env["EUREKA_AUTH_MODE"] == "subscription"):
            # Runtime boolean must not enter Harbor's secret-valued extra_env.
            env["CLAUDE_FORCE_OAUTH"] = "1"
        self._persistent_env.update(env)

    def missing_deliverables(self):
        deliverables = self.metadata["deliverables"] if self.stage == 0 else self.stages[self.stage]["deliverables"]
        return [name for name in deliverables if not (self.session / "workspace" / name).exists()]

    def search_stops(self):
        log = self.trial_paths.trial_dir / "proxy_agent.log"
        return log.read_text().count(" stopped ") if log.exists() else 0

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec or EXEC_TIMEOUT_SEC,
                                  user=user)

    async def download_dir(self, source_dir, target_dir):
        if not str(source_dir).startswith(WORKSPACE + "/"):
            return await super().download_dir(source_dir, target_dir)
        rel = Path(source_dir).relative_to(WORKSPACE)
        if (self.session / "handed" / rel).is_dir():
            collect(self.session / "handed" / rel, Path(target_dir), None)
        else:
            collect(self.session / "workspace" / rel, Path(target_dir), self.metadata["mechanisms_max_mb"])

    def publish_simulator_runtime(self, status):
        if not getattr(self, "simulator_runtime_path", None):
            return
        state = dict(self.simulator_runtime, status=status, updated_at=time.time())
        temporary = self.simulator_runtime_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(self.simulator_runtime_path)

    def stop_simulator(self):
        if self.simulator is None:
            return
        self.publish_simulator_runtime("stopping")
        group = self.simulator.pid
        for sig, wait_sec in ((signal.SIGTERM, 10), (signal.SIGKILL, 60)):
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                break
            deadline = time.time() + wait_sec
            while time.time() < deadline:
                self.simulator.poll()
                try:
                    os.killpg(group, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.5)
        self.simulator = None
        self.simulator_url = ""
        self.publish_simulator_runtime("stopped")

    async def stop(self, delete):
        try:
            await super().stop(delete)
        finally:
            try:
                if getattr(self, "judge_service", None) is not None:
                    await asyncio.to_thread(self.judge_service.stop)
                    self.judge_service = None
                for server in self.bridges:
                    server.shutdown()
                    server.server_close()
                self.bridges = []
                for server in self.proxies:
                    proxy.stop(server)
                await asyncio.to_thread(self.stop_simulator)
            finally:
                await self._close_server_transport()
                self.restore_artifact_mounts()
                if self.session is not None:
                    shutil.rmtree(self.session, ignore_errors=True)
