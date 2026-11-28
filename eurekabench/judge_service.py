"""Verifier-only host service: each native judge phase gets a fresh OS sandbox."""
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def judged_criteria(section, *, include_machine_judges=False):
    return [c for c in section["criteria"]
            if not c.get("machine") or (include_machine_judges and c.get("judge"))]

def normalize_verdict(entry):
    v = entry.get("verdict") if isinstance(entry, dict) else entry
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("true", "pass", "yes"):
            return True
        if v in ("false", "fail", "no"):
            return False
        return None
    if isinstance(v, bool):
        return v
    return None

def section_missing(returned, criteria):
    missing = []
    for c in criteria:
        entry = (returned or {}).get(c["id"])
        if not isinstance(entry, dict) or "verdict" not in entry:
            missing.append(c["id"])
            continue
        v = entry["verdict"]
        if isinstance(v, bool) or v is None:
            continue
        if normalize_verdict(entry) is None and str(v).strip().lower() not in ("null", "none", ""):
            missing.append(c["id"])
    return missing

def _load_judgement(path):
    if path.is_symlink():
        raise RuntimeError("judge output must be a regular file, not a symbolic link")
    return json.loads(path.read_text())

def read_judgement(path):
    try:
        judgement = _load_judgement(path)
    except (OSError, ValueError):
        return None
    return judgement if isinstance(judgement, dict) else None

def verdict_problem(path, names, rubric, criteria_selector=None):
    if not path.is_file():
        return "does not exist yet"
    try:
        judgement = _load_judgement(path)
    except Exception as exc:
        return f"is not readable JSON ({type(exc).__name__})"
    if not isinstance(judgement, dict):
        return "is not a JSON object"
    absent = []
    select = criteria_selector or judged_criteria
    for name in names:
        returned = judgement.get(name)
        absent += section_missing(returned if isinstance(returned, dict) else {}, select(rubric[name]))
    if absent:
        return "is missing a verdict for these criteria: " + ", ".join(absent)
    return None


PHASES = {'sc_tests': 'scientific_constraints', 'si': 'insights'}
CLIENT_FILES = {'AGENTS.md', 'CLAUDE.md', 'bb_cli.py'}
PRIVATE_OUTPUTS = {'eval_results.json', 'score.json', 'reward.json', 'reward.txt',
                   'pipeline.json', 'judgement.json', 'judge_notes.md'}


def regular_bytes(path):
    """Read only one regular, single-link file, without following a final link."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RuntimeError('phase handoff refuses special or multiply-linked files')
        with os.fdopen(descriptor, 'rb', closefd=False) as stream:
            return stream.read()
    finally:
        os.close(descriptor)


def snapshot_stage(root, code_file=None):
    """The trusted verifier supplies one freshly staged workspace, never paths."""
    if root.is_symlink() or root.resolve() != root:
        raise RuntimeError('phase handoff root is not a canonical private directory')
    files = {}
    for folder, directories, names in os.walk(root, followlinks=False):
        folder = Path(folder)
        for name in directories:
            if (folder / name).is_symlink():
                raise RuntimeError('phase handoff refuses directory links')
        if folder == root:
            directories[:] = [name for name in directories if name not in ('tmp', 'observations')]
        for name in names:
            path = folder / name
            relative = path.relative_to(root)
            if folder == root and name in PRIVATE_OUTPUTS:
                raise RuntimeError('phase workspace contains private verifier or previous judge output')
            if folder == root and name in CLIENT_FILES:
                continue  # Recreated from this phase's own simulator/session.
            if name == code_file:
                continue
            files[str(relative)] = regular_bytes(path)
    return files


async def run_phase(environment, agent, model, effort, prompt, rubric, timeout_sec, gpu_enabled):
    import importlib
    from harbor.models.agent.context import AgentContext
    from eurekabench.launch import AGENTS, native_agent_options

    module, name = AGENTS[agent].split(":")
    cls = getattr(importlib.import_module(module), name)
    options = native_agent_options(agent, f"http://127.0.0.1:{environment.proxy_port}", effort,
                                   os.environ.get("EUREKA_AUTH_MODE", "api"), web_search=False)
    if not gpu_enabled:
        options["extra_env"]["CUDA_VISIBLE_DEVICES"] = ""
    native = cls(logs_dir=environment.trial_paths.agent_dir, model_name=model, **options)
    with environment.scoped_exec_env(native.extra_env):
        await native.setup(environment)
        workspace = environment.session / "workspace"
        output = workspace / "judgement.json"
        def snapshot():
            return {str(p.relative_to(workspace)): hashlib.sha256(regular_bytes(p)).hexdigest()
                    for name in ("submission", "circuit")
                    for p in (workspace / name).rglob("*") if p.is_file() and not p.is_symlink()}
        original = snapshot()
        started = time.monotonic()
        deadline = started + timeout_sec
        transcripts, rounds, modified = [], 0, False
        message = prompt
        log = environment.trial_paths.agent_dir / ('codex.txt' if agent == 'codex' else 'claude-code.txt')
        for index in range(13):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rounds += 1
            context = AgentContext()
            operation = native.run if index == 0 else native.resume
            try:
                await asyncio.wait_for(operation(message, environment, context), remaining)
            except asyncio.TimeoutError:
                break
            finally:
                if log.is_file():
                    transcripts.append(regular_bytes(log).decode(errors='replace'))
            modified = snapshot() != original
            if modified:
                break
            issue = verdict_problem(output, list(rubric), rubric)
            if issue is None or time.monotonic() - started > 0.95 * timeout_sec:
                break
            message = (f"Please continue. judgement.json {issue}. Use the finish tool only after it holds "
                       "every criterion id with a verdict of true, false or null.")
        notes = workspace / 'judge_notes.md'
        modified = modified or snapshot() != original
        if notes.is_symlink():
            raise RuntimeError('judge notes must not be a symbolic link')
        return {"judgement": None if modified else read_judgement(output), "submission_modified": modified,
                "notes": regular_bytes(notes).decode() if notes.is_file() else None,
                "transcript": "".join(transcripts), "rounds": rounds,
                "seconds": round(time.monotonic() - started, 1)}


class JudgeService:
    def __init__(self, parent):
        if not parent.is_verifier or not parent.strict_network:
            raise RuntimeError('independent judging requires the strict verifier environment')
        self.parent = parent
        self.key = secrets.token_hex(32)
        self.lock = threading.Lock()
        self.active_lock = threading.Lock()
        self.active = None
        self.finished = threading.Event()
        self.finished.set()
        self.stopping = False
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if self.path != '/' or not 0 < size <= 2 * 1024 * 1024:
                        raise ValueError('invalid phase request')
                    request = json.loads(self.rfile.read(size))
                    result = owner.request(request)
                    body = json.dumps({'success': True, 'result': result}).encode()
                except Exception as error:
                    body = json.dumps({'success': False, 'error': f'{type(error).__name__}: {error}'}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def validate_request(self, request):
        if not isinstance(request, dict) or set(request) != {'key', 'index', 'phase', 'prompt'}:
            raise ValueError('invalid phase request fields')
        if not isinstance(request['key'], str) or not secrets.compare_digest(request['key'], self.key):
            raise ValueError('request rejected')
        index, phase, prompt = request['index'], request['phase'], request['prompt']
        if type(index) is not int or not 0 <= index < len(self.parent.judges) or phase not in PHASES:
            raise ValueError('unconfigured judge or phase')
        if not isinstance(prompt, str) or len(prompt.encode()) > 1024 * 1024:
            raise ValueError('invalid phase prompt')
        return index, phase, prompt

    def request(self, request):
        index, phase, prompt = self.validate_request(request)
        with self.lock:
            if self.stopping:
                raise RuntimeError('judge service is stopping')
            self.finished.clear()
            try:
                return asyncio.run(self.run(index, phase, prompt))
            finally:
                with self.active_lock:
                    self.active = None
                self.finished.set()

    async def run(self, index, phase, prompt):
        from harbor.models.task.config import TaskConfig
        from harbor.models.trial.paths import TrialPaths
        from eurekabench.environment import Sandbox, free_port
        import yaml
        with self.active_lock:
            self.active = (asyncio.get_running_loop(), asyncio.current_task())
        parent = self.parent
        agent, model = parent.judges[index]  # Never accept a caller-selected model/proxy.
        settings = parent.metadata.get('judge', {})
        with_simulator = phase == 'si' and settings.get('judge_kit', True)
        code_file = next((Path(name).name for name in parent.metadata['deliverables'] if name.endswith('.py')), None)
        excluded_code = code_file if phase == 'si' and not settings.get('code_in_insights', False) else None
        source = (parent.trial_paths.verifier_dir / 'sc-stage' if phase == 'sc_tests'
                  else parent.session / 'workspace')
        files = snapshot_stage(source, excluded_code)
        source = yaml.safe_load((parent.task_dir / 'tests/rubric.yaml').read_text())
        section = PHASES[phase]
        rubric = {section: source[section]}
        session_id = f'judge-{index}-{phase}-{secrets.token_hex(6)}'
        trial_dir = parent.trial_paths.trial_dir / 'verifier/judge_sandboxes' / session_id
        saved_phase = parent.trial_paths.trial_dir / 'verifier/judges' / f'{index}-{agent}-{model.split("/")[-1]}' / phase
        saved_phase.mkdir(parents=True, exist_ok=True)
        trial = TrialPaths(trial_dir=trial_dir)
        trial.mkdir()
        config = TaskConfig.model_validate_toml((parent.task_dir / 'task.toml').read_text())
        logger = logging.getLogger(session_id)
        handler = logging.FileHandler(trial_dir / 'sandbox.log')
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        child = Sandbox(environment_dir=parent.task_dir / 'environment', environment_name=session_id,
            session_id=session_id, trial_paths=trial, task_env_config=config.environment, logger=logger,
            mounts=[{'type': 'bind', 'source': str(trial.agent_dir), 'target': '/logs/agent'},
                    {'type': 'bind', 'source': str(trial.verifier_dir), 'target': '/logs/verifier'},
                    {'type': 'bind', 'source': str(trial.artifacts_dir), 'target': '/logs/artifacts'}],
            sif_dir=parent.sif_dir, venvs_dir=parent.venvs_dir,
            singularity_image_cache_dir=trial_dir / 'image-cache', agent=agent, model=model,
            proxy_port=free_port(), judges=f'{agent}:{model}', judge_effort=parent.judge_effort,
            gpu=parent.gpu, gpu_type=parent.gpu_type, judge_mode=True, judge_with_simulator=with_simulator)
        audit = {'index': index, 'phase': phase, 'agent': agent, 'model': model,
                 'artifact_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
                 'boundary': 'fresh_apptainer_pid_mount_net', 'completed': False}
        def publish(status):
            runtime = {**audit, 'status': status, 'updated_at': time.time(),
                       'session': str(child.session) if child.session else None,
                       'pid': child._server_process.pid if getattr(child, '_server_process', None) else None,
                       'native_transcript': str(trial.agent_dir / ('codex.txt' if agent == 'codex' else 'claude-code.txt')),
                       'phase_trial': str(trial_dir)}
            temporary = saved_phase / 'runtime.tmp'
            temporary.write_text(json.dumps(runtime, indent=2) + '\n')
            temporary.replace(saved_phase / 'runtime.json')
        publish('starting')
        try:
            await asyncio.wait_for(child.start(force_build=False), 2100)
            workspace = child.session / 'workspace'
            # The simulator owns the observations directory inode. Preserve it
            # and fresh tmp; replace only workspace entries irrelevant to this phase.
            for entry in workspace.iterdir():
                if entry.name in ('observations', 'tmp'):
                    continue
                if with_simulator and entry.is_file() and not entry.is_symlink():
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            for name, data in files.items():
                destination = workspace / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            gpu_phases = settings.get('gpu_phases')
            gpu_enabled = gpu_phases is None or phase in gpu_phases or {
                'sc_tests': 'sc_c', 'si': 'insights_strict'}[phase] in gpu_phases
            publish('running')
            returned = await run_phase(child, agent, model, parent.judge_effort, prompt, rubric,
                                       settings.get('timeout_sec', 7200), gpu_enabled)
            audit['completed'] = True
            return returned
        finally:
            try:
                for name in ('codex.txt', 'claude-code.txt', 'sessions', 'trajectory.json'):
                    origin = trial.agent_dir / name
                    destination = saved_phase / name
                    if origin.is_dir() and not origin.is_symlink():
                        for folder, directories, names in os.walk(origin, followlinks=False):
                            directories[:] = [d for d in directories if not (Path(folder) / d).is_symlink()]
                            for name in names:
                                item = Path(folder) / name
                                if not item.is_symlink() and item.is_file():
                                    target = destination / item.relative_to(origin)
                                    target.parent.mkdir(parents=True, exist_ok=True)
                                    target.write_bytes(regular_bytes(item))
                    elif origin.is_file() and not origin.is_symlink():
                        destination.write_bytes(regular_bytes(origin))
            finally:
                try:
                    await asyncio.wait_for(child.stop(delete=True), 180)
                finally:
                    audit['session_removed'] = child.session is None or not child.session.exists()
                    publish('completed' if audit['completed'] and audit['session_removed'] else 'failed')
                    (trial_dir / 'isolation.json').write_text(json.dumps(audit, indent=2) + '\n')
                    logger.removeHandler(handler)
                    handler.close()

    def stop(self):
        self.stopping = True
        self.server.shutdown()
        with self.active_lock:
            if self.active is not None:
                loop, task = self.active
                loop.call_soon_threadsafe(task.cancel)
        if not self.finished.wait(timeout=200):
            raise RuntimeError('independent judge sandbox did not finish cleanup')
        self.server.server_close()
        self.thread.join(timeout=5)
