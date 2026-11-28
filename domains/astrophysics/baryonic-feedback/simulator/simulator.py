import json
import contextlib
import importlib.util
import io
import secrets
import stat
import sys
import tempfile
import os
import re
import threading
from pathlib import Path, PurePosixPath

import h5py
import requests
from globus_sdk import NativeAppAuthClient, RefreshTokenAuthorizer, TransferAPIError, TransferClient
from globus_sdk.scopes import TransferScopes

CLIENT_ID = "61338d24-54d5-408f-a10d-66c06b59f6d2"
COLLECTION = "fa06ab4e-3fb5-436e-b535-99b4995553ad"
HTTPS_SCOPE = f"https://auth.globus.org/scopes/{COLLECTION}/https"
TRANSFER_RS = "transfer.api.globus.org"

CATALOG_ROOT = "/FOF_Subfind"


def default_data_dir():
    explicit = os.environ.get("ASTRO_DATA_DIR")
    if explicit:
        return explicit
    root = os.environ.get("DATA_ROOT")
    if root:
        return os.path.join(root, "dreams_cdm_mw")
    return "./dreams_data"


def default_token_file():
    explicit = os.environ.get("DREAMS_TOKEN_FILE")
    if explicit:
        return Path(explicit)
    return Path.home() / ".config" / "dreams" / "globus_tokens.json"


def trailing_int(name):
    m = re.search(r"(\d+)$", Path(name).stem)
    return int(m.group(1)) if m else None


def remote_path(path, allow_root=False):
    if not isinstance(path, str) or not path.startswith("/") or any(
            ord(c) < 32 or c in "\\%?#" for c in path):
        raise ValueError("invalid archive path")
    parts = path.split("/")[1:]
    if path == "/" and allow_root:
        return path
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("invalid archive path")
    if parts[0] not in ("FOF_Subfind", "Parameters", "Sims"):
        raise ValueError("archive path is outside the simulation collection")
    return path


def simulation_name(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
            or trailing_int(value) is None):
        raise ValueError("simulation name must be one archive entry, without a path")
    return value


def snapshot_number(value):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]{1,3}", str(value)):
        raise ValueError("snapshot must be an integer from 0 to 90")
    result = int(value)
    if not 0 <= result <= 90:
        raise ValueError("snapshot must be an integer from 0 to 90")
    return result


class SessionCache:
    """Anchor a cache inode; never follow links during host I/O."""
    def __init__(self, root):
        root = Path(root).absolute()
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or root.resolve() != root:
            raise ValueError("cache root must be a real directory")
        self.root = root
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __del__(self):
        if getattr(self, "fd", None) is not None:
            with contextlib.suppress(OSError):
                self.close()

    def assert_root(self):
        current = self.root.lstat()
        anchor = os.fstat(self.fd)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != (anchor.st_dev, anchor.st_ino):
            raise ValueError("cache root was replaced")

    @contextlib.contextmanager
    def parent(self, relative, create=False):
        self.assert_root()
        parts = PurePosixPath(relative).parts
        if (not parts or relative.startswith("/") or
                any(part in ("", ".", "..") for part in relative.split("/"))):
            raise ValueError("invalid cache path")
        fd = os.dup(self.fd)
        try:
            for part in parts[:-1]:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd, parts[-1]
            self.assert_root()
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def reader(self, relative):
        with self.parent(relative) as (parent, name):
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("cache input must be a single-link regular file")
                with os.fdopen(fd, "rb", closefd=False) as source:
                    yield source
            finally:
                os.close(fd)

    def read_text(self, relative):
        try:
            with self.reader(relative) as source:
                data = source.read(65537)
            if len(data) > 65536:
                raise ValueError("cache metadata is too large")
            return data.decode()
        except FileNotFoundError:
            return None

    def path(self, relative):
        return str(self.root / relative)

    def present(self, relative):
        try:
            with self.reader(relative) as source:
                return os.fstat(source.fileno()).st_size > 0
        except FileNotFoundError:
            return False

    def write(self, relative, chunks):
        with self.parent(relative, create=True) as (parent, name):
            try:
                previous = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                previous = None
            if previous and (not stat.S_ISREG(previous.st_mode) or previous.st_nlink != 1):
                raise ValueError("cache output must be a single-link regular file")
            temporary = ".download-" + secrets.token_hex(12)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as target:
                    for chunk in chunks:
                        target.write(chunk)
                self.assert_root()
                os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary, dir_fd=parent)

    def write_text(self, relative, value):
        self.write(relative, [value.encode()])


class DreamsSimulator:
    def __init__(self, data_dir=None, token_file=None):
        self.cache = SessionCache(data_dir or default_data_dir())
        self.data_dir = str(self.cache.root)
        self.fetch_lock = threading.RLock()
        self.token_file = Path(token_file) if token_file else default_token_file()
        self.tc = None
        self.https_server = None
        self.https_auth = None
        self.catalog_templates = {}
        self.connect_lock = threading.Lock()

    def login(self, extra_scopes=()):
        if not sys.stdin.isatty():
            raise RuntimeError(
                "DREAMS archive authorization is not ready. Request access through the official "
                "DREAMS data-access form, then run scripts/run.sh --domain astrophysics "
                "--problem baryonic-feedback --authorize-data in an interactive terminal.")
        client = NativeAppAuthClient(CLIENT_ID)
        scopes = [TransferScopes.all, HTTPS_SCOPE, *extra_scopes]
        client.oauth2_start_flow(requested_scopes=scopes, refresh_tokens=True)
        print("\n=== Globus authorization needed ===")
        print("Open this URL in any browser, log in, and approve access:\n")
        print(client.oauth2_get_authorize_url())
        try:
            code = input("\nPaste the authorization code here and press Enter: ").strip()
        except EOFError:
            raise RuntimeError(
                f"no usable Globus token at {self.token_file} and no terminal to log in "
                "from; authorize access to the archive once in an interactive terminal")
        tokens = client.oauth2_exchange_code_for_tokens(code).by_resource_server
        self.token_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.token_file.is_symlink():
            raise RuntimeError("credential file must not be a symbolic link")
        descriptor, temporary = tempfile.mkstemp(prefix=".globus-login-", dir=self.token_file.parent)
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(tokens, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.token_file)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
        return tokens

    def make_authorizer(self, tokens, resource_server):
        tok = tokens[resource_server]
        return RefreshTokenAuthorizer(
            tok["refresh_token"],
            NativeAppAuthClient(CLIENT_ID),
            access_token=tok["access_token"],
            expires_at=tok.get("expires_at_seconds"),
        )

    def connect(self):
        with self.connect_lock:
            if self.tc is not None:
                return
            if self.token_file.exists():
                tokens = json.loads(self.token_file.read_text())
            else:
                tokens = self.login()
            tc = TransferClient(authorizer=self.make_authorizer(tokens, TRANSFER_RS))
            try:
                tc.operation_ls(COLLECTION, path="/")
            except TransferAPIError as err:
                if err.info.consent_required:
                    tokens = self.login(extra_scopes=err.info.consent_required.required_scopes)
                    tc = TransferClient(authorizer=self.make_authorizer(tokens, TRANSFER_RS))
                    tc.operation_ls(COLLECTION, path="/")
                else:
                    raise
            endpoint = tc.get_endpoint(COLLECTION)
            https_server = endpoint.data.get("https_server")
            if not https_server:
                raise RuntimeError("the DREAMS collection has no HTTPS server enabled; "
                                   "direct download is not possible")
            if COLLECTION not in tokens:
                tokens = self.login()
            self.tc = tc
            self.https_server = https_server.rstrip("/")
            self.https_auth = self.make_authorizer(tokens, COLLECTION)

    def ls(self, path):
        path = remote_path(path, allow_root=True)
        self.connect()
        result = [dict(name=e["name"], type=e["type"], size=e.get("size", 0))
                  for e in self.tc.operation_ls(COLLECTION, path=path)]
        for entry in result:
            name = entry["name"]
            if (not isinstance(name, str) or name in ("", ".", "..") or
                    any(ord(c) < 32 or c in "/\\%?#" for c in name)):
                raise ValueError("archive returned an invalid entry name")
        return result

    def fetch(self, relpath):
        relative = remote_path(relpath)[1:]
        with self.fetch_lock:
            if self.cache.present(relative):
                return self.cache.path(relative)
            self.connect()
            url = self.https_server + requests.utils.quote(relpath, safe="/")
            with requests.get(url, headers={"Authorization": self.https_auth.get_authorization_header()},
                              stream=True, timeout=600) as response:
                response.raise_for_status()
                self.cache.write(relative, response.iter_content(chunk_size=1 << 20))
            return self.cache.path(relative)

    def open_cached(self, path):
        candidate = Path(path)
        if not candidate.is_absolute():
            raise ValueError("expected an absolute cache path")
        try:
            relative = str(candidate.relative_to(self.cache.root))
        except ValueError:
            raise ValueError("file is outside this session cache") from None
        return self.cache.reader(relative)

    def suite_path(self):
        cached = self.cache.read_text("suite_path.txt")
        if cached is not None:
            path = remote_path(cached.strip())
            if not path.startswith(CATALOG_ROOT + "/"):
                raise ValueError("invalid suite cache")
            return path
        queue = [(CATALOG_ROOT, 0)]
        seen = []
        while queue:
            path, depth = queue.pop(0)
            entries = self.ls(path)
            subdirs = [e for e in entries if e["type"] == "dir"]
            simdirs = [e for e in subdirs if trailing_int(e["name"]) is not None]
            seen.append(f"{path}: {[e['name'] for e in entries][:12]}")
            low = path.lower()
            if "cdm" in low and "mw" in low and "nbody" not in low and len(simdirs) >= 8:
                self.cache.write_text("suite_path.txt", path)
                return path
            if depth < 3 and len(subdirs) < 30:
                for e in subdirs:
                    queue.append((f"{path}/{e['name']}", depth + 1))
        raise RuntimeError("could not locate the CDM Milky-Way zoom-in suite under "
                           f"{CATALOG_ROOT}. Listings seen:\n" + "\n".join(seen))

    def kind_suite(self, kind):
        if kind not in ("hydro", "nbody"):
            raise ValueError(f"unknown kind {kind!r}, use 'hydro' or 'nbody'")
        return self.suite_path() + ("_Nbody" if kind == "nbody" else "")

    def sim_names(self):
        suite = self.suite_path()
        dirs = [e["name"] for e in self.ls(suite)
                if e["type"] == "dir" and trailing_int(e["name"]) is not None]
        return suite, sorted(dirs, key=trailing_int)

    def list_simulations(self):
        suite, names = self.sim_names()
        return {"suite": suite, "n_simulations": len(names), "simulations": names}

    def params_file(self):
        suite = self.suite_path()
        parts = [p.lower() for p in suite.strip("/").split("/")[1:]]
        files = []
        queue = [("/Parameters", 0)]
        while queue:
            path, depth = queue.pop(0)
            for e in self.ls(path):
                full = f"{path}/{e['name']}"
                if e["type"] == "file":
                    files.append(full)
                elif depth < 5:
                    queue.append((full, depth + 1))
        scores = [sum(p in f.lower() for p in parts) for f in files]
        best = max(scores, default=0)
        candidates = [f for f, s in zip(files, scores) if s == best and s > 0]
        if len(candidates) != 1:
            raise RuntimeError(f"expected exactly one parameter file matching {parts} "
                               f"under /Parameters, found {candidates}")
        return self.fetch(candidates[0])

    def get_params(self):
        path = self.params_file()
        with self.open_cached(path) as raw:
            f = io.TextIOWrapper(raw, encoding="utf-8")
            columns = f.readline().strip().lstrip("#").replace(",", " ").split()
            n_rows = sum(1 for line in f if line.strip())
            f.detach()
        return {"path": path, "columns": columns, "n_simulations": n_rows,
                "note": "plain text, a header line naming the columns, then one row "
                        "per simulation in box order"}

    def find_catalog(self, suite, sim_name, tag):
        for base in [f"{suite}/{sim_name}", f"{suite}/{sim_name}/output"]:
            try:
                entries = self.ls(base)
            except TransferAPIError:
                continue
            hits = [e for e in entries if e["type"] == "file"
                    and tag in e["name"] and e["name"].endswith(".hdf5")]
            if hits:
                return [f"{base}/{e['name']}" for e in hits]
            groupdirs = [e for e in entries if e["type"] == "dir" and tag in e["name"]]
            if groupdirs:
                gbase = f"{base}/{groupdirs[0]['name']}"
                inner = [e for e in self.ls(gbase)
                         if e["type"] == "file" and e["name"].endswith(".hdf5")]
                if inner:
                    return [f"{gbase}/{e['name']}" for e in inner]
        raise RuntimeError(f"no catalog for output {tag} under {suite}/{sim_name}")

    def catalog_paths(self, sim_name, snapshot=90, kind="hydro"):
        sim_name = simulation_name(sim_name)
        tag = f"{snapshot_number(snapshot):03d}"
        suite = self.kind_suite(kind)
        cached = self.cache.read_text(f"catalog_template_{kind}.txt")
        if kind not in self.catalog_templates and cached is not None:
            self.catalog_templates[kind] = cached.strip()
        template = self.catalog_templates.get(kind)
        if template:
            rel = template.format(suite=suite, sim=sim_name, tag=tag)
            if not remote_path(rel).startswith(suite + "/" + sim_name + "/"):
                raise ValueError("catalog template points outside its simulation")
            try:
                return [self.fetch(rel)]
            except Exception:
                self.catalog_templates.pop(kind, None)
        rels = self.find_catalog(suite, sim_name, tag)
        if len(rels) == 1:
            template = rels[0].replace(suite, "{suite}").replace(f"/{sim_name}/", "/{sim}/")
            template = template.replace(tag, "{tag}")
            self.catalog_templates[kind] = template
            self.cache.write_text(f"catalog_template_{kind}.txt", template)
        return [self.fetch(r) for r in rels]

    def get_group_catalog(self, sim_name, snapshot=90, kind="hydro"):
        paths = self.catalog_paths(sim_name, snapshot, kind)
        with self.open_cached(paths[0]) as source, h5py.File(source, "r") as f:
            for name in ("Header", "Group", "Subhalo"):
                if name in f and not isinstance(f.get(name, getlink=True), h5py.HardLink):
                    raise ValueError("catalog metadata must not follow HDF5 links")
            header = dict(f["Header"].attrs)
            group_fields = sorted(f["Group"].keys()) if "Group" in f else []
            subhalo_fields = sorted(f["Subhalo"].keys()) if "Subhalo" in f else []
        n_subhalos = header.get("Nsubgroups_Total", header.get("Nsubhalos_Total", -1))
        return {"path": paths[0], "paths": paths, "n_files": len(paths), "kind": kind,
                "redshift": float(header["Redshift"]),
                "box_size_ckpc_h": float(header["BoxSize"]),
                "n_groups": int(header.get("Ngroups_Total", -1)),
                "n_subhalos": int(n_subhalos),
                "group_fields": group_fields,
                "subhalo_fields": subhalo_fields}

    def snapshot_relpath(self, sim_name, snapshot=90, kind="hydro"):
        sim_name = simulation_name(sim_name)
        snapshot = snapshot_number(snapshot)
        suite = self.kind_suite(kind)
        return f"/Sims{suite[len(CATALOG_ROOT):]}/{sim_name}/snap_{snapshot:03d}.hdf5"

    def get_snapshot(self, sim_name, snapshot=90, kind="hydro"):
        path = self.fetch(self.snapshot_relpath(sim_name, snapshot, kind))
        with self.open_cached(path) as source, h5py.File(source, "r") as f:
            if not isinstance(f.get("Header", getlink=True), h5py.HardLink):
                raise ValueError("snapshot metadata must not follow HDF5 links")
            part_types = sorted(k for k in f.keys() if k.startswith("PartType"))
            if any(not isinstance(f.get(name, getlink=True), h5py.HardLink) for name in part_types):
                raise ValueError("snapshot metadata must not follow HDF5 links")
            header = dict(f["Header"].attrs)
            part_types = sorted(k for k in f.keys() if k.startswith("PartType"))
            fields = {p: sorted(f[p].keys()) for p in part_types}
        return {"path": path, "kind": kind,
                "redshift": float(header["Redshift"]),
                "box_size_ckpc_h": float(header["BoxSize"]),
                "n_particles_by_type": [int(n) for n in header["NumPart_Total"]],
                "mass_table": [float(m) for m in header["MassTable"]],
                "particle_fields": fields}


from urllib.parse import urlparse


MOUNT = "dreams_data"
COMMANDS = ('list_simulations', 'get_params', 'get_group_catalog', 'get_snapshot')
EVAL_METHODS = ('list_simulations', 'get_params', 'params_file', 'catalog_paths', 'sim_names', 'suite_path', 'kind_suite', 'fetch', 'ls', 'snapshot_relpath', 'get_group_catalog', 'get_snapshot')
VERIFIER_COMMANDS = COMMANDS + ("call", "container_data_dir", "evaluate")


def map_paths(value, src, dst):
    if isinstance(value, str):
        return value.replace(src, dst)
    if isinstance(value, dict):
        return {k: map_paths(v, src, dst) for k, v in value.items()}
    if isinstance(value, list):
        return [map_paths(v, src, dst) for v in value]
    return value


class Simulator:
    def __init__(self, export_dir, export_prefix, work_dir, record_path="", bridge_key=""):
        workspace = Path(export_dir).resolve().parent
        self.work_dir = Path(work_dir).resolve()
        if self.work_dir.is_relative_to(workspace):
            raise ValueError("archive work directory must be outside the agent workspace")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        # The service's authoritative downloads and metadata are never agent-writable.
        self.sim = DreamsSimulator(data_dir=str(self.work_dir / "exploration-archive"))
        self.public_cache = SessionCache(workspace / MOUNT)
        self.prefix = export_prefix.rsplit("/", 1)[0] + "/" + MOUNT
        self.workspace = workspace
        self.record_path = record_path
        self.bridge_key = bridge_key
        self.accessed = set()
        self.lock = threading.Lock()
        if self.record_path:
            self.record(None)

    def report(self, value):
        """Publish detached data copies; workspace files are never read back."""
        exported = set()
        origin = Path(self.sim.data_dir)

        def publish(item):
            if isinstance(item, str) and item == str(origin):
                return self.prefix
            if isinstance(item, str) and item.startswith(str(origin) + os.sep):
                relative = str(Path(item).relative_to(origin))
                if relative not in exported:
                    with self.sim.cache.reader(relative) as source:
                        chunks = iter(lambda: source.read(1024 * 1024), b"")
                        self.public_cache.write(relative, chunks)
                    exported.add(relative)
                return self.prefix + "/" + relative
            if isinstance(item, dict):
                return {key: publish(value) for key, value in item.items()}
            if isinstance(item, list):
                return [publish(value) for value in item]
            return item

        return publish(value)

    def served(self, function, params, logged=False):
        if logged:
            params["sim_name"] = simulation_name(params["sim_name"])
            if params["sim_name"] not in self.sim.sim_names()[1]:
                raise ValueError("simulation name is not a canonical archive entry")
            params["snapshot"] = snapshot_number(params.get("snapshot", 90))
            if params.get("kind", "hydro") not in ("hydro", "nbody"):
                raise ValueError("unknown simulation kind")
            self.record(params["sim_name"])
        try:
            result = function(**params)
        except Exception as exc:
            message = str(exc).replace(self.sim.data_dir, self.prefix).replace(os.path.expanduser("~"), "~")
            raise RuntimeError(f"{type(exc).__name__}: {message}") from None
        self.record(params.get("sim_name") if logged else None)
        return self.report(result)

    def record(self, sim_name):
        with self.lock:
            if sim_name:
                self.accessed.add(str(sim_name))
            if not self.record_path:
                return
            boxes = set(self.accessed)
            root = Path(self.sim.data_dir)
            if root.is_dir():
                for p in root.rglob("box_*"):
                    if (not p.is_symlink() and p.is_dir() and
                            any(not f.is_symlink() and f.is_file() for f in p.rglob("*"))):
                        boxes.add(simulation_name(p.name))
            record = Path(self.record_path)
            if record.is_symlink() or record.parent.resolve() != record.parent:
                raise ValueError("access record must not follow a link")
            if record.exists() and (not record.is_file() or record.stat().st_nlink != 1):
                raise ValueError("access record must be a single-link regular file")
            descriptor, temporary = tempfile.mkstemp(prefix=".accessed-", dir=record.parent)
            try:
                with os.fdopen(descriptor, "w") as f:
                    json.dump({"n_accessed": len(boxes),
                               "boxes": sorted(boxes, key=lambda n: trailing_int(n) or 0)}, f, indent=2)
                os.replace(temporary, record)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary)

    def list_simulations(self):
        return self.served(self.sim.list_simulations, {})

    def get_params(self):
        return self.served(self.sim.get_params, {})

    def get_group_catalog(self, sim_name, snapshot=90, kind='hydro'):
        return self.served(self.sim.get_group_catalog, {"sim_name": sim_name, "snapshot": snapshot, "kind": kind}, logged=True)

    def get_snapshot(self, sim_name, snapshot=90, kind='hydro'):
        return self.served(self.sim.get_snapshot, {"sim_name": sim_name, "snapshot": snapshot, "kind": kind}, logged=True)

    def container_data_dir(self):
        return self.prefix

    def call(self, key, name, args=(), kwargs=None):
        if not self.bridge_key or not isinstance(key, str) or not secrets.compare_digest(key, self.bridge_key) or name not in EVAL_METHODS:
            raise ValueError("request rejected")
        return self.report(getattr(self.sim, name)(*args, **(kwargs or {})))

    def evaluate(self, key, inputs):
        if (not self.bridge_key or not isinstance(key, str) or
                not secrets.compare_digest(key, self.bridge_key)):
            raise ValueError("request rejected")
        if inputs != {"mechanisms": "/workspace/mechanisms"}:
            raise ValueError("expected only /workspace/mechanisms")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        record = tests / "accessed_sims.json"
        if not record.is_file() or record.is_symlink():
            raise RuntimeError("trusted simulation access record is missing")
        spec = importlib.util.spec_from_file_location("trusted_baryonic_evaluator", tests / "evaluate.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        with tempfile.TemporaryDirectory(prefix="evaluation-", dir=self.work_dir) as folder:
            output = Path(folder) / "results.json"
            # Evaluation has a fresh authoritative cache, independent of both
            # public exports and exploration/access tracking.
            verification = DreamsSimulator(data_dir=str(Path(folder) / "archive"))
            evaluator.main(str(self.workspace / "mechanisms/mechanism.py"), str(output),
                           data_dir=verification.data_dir, accessed_file=str(record),
                           image=os.environ["EUREKA_AGENT_IMAGE"], archive_factory=lambda **kwargs: verification)
            return json.loads(output.read_text())

    def extra_hosts(self):
        self.sim.connect()
        host = urlparse(self.sim.https_server).hostname
        return [host] if host else []

    def passthrough(self, verb, relpath, headers):
        headers = {k.lower(): v for k, v in headers.items()}
        if not self.bridge_key or headers.get("authorization") != f"Bearer {self.bridge_key}":
            return 403, {"Content-Type": "text/plain"}, b"request rejected"
        if verb not in ("GET", "HEAD"):
            return 405, {"Content-Type": "text/plain"}, b"method not allowed"
        relpath = remote_path(relpath)
        self.sim.connect()
        forward = {"Authorization": self.sim.https_auth.get_authorization_header()}
        if "range" in headers:
            forward["Range"] = headers["range"]
        r = requests.request(verb, self.sim.https_server + requests.utils.quote(relpath), headers=forward,
                             timeout=600)
        kept = {k: r.headers[k] for k in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges")
                if k in r.headers}
        return r.status_code, kept, (b"" if verb == "HEAD" else r.content)
