import contextlib
import importlib.util
import json
import shutil
import uuid
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import tempfile
import stat
import threading
import urllib.parse
import urllib.request

import h5py
import numpy as np

BASE_URL = "https://users.flatironinstitute.org/~camels"
GENERATION = "L25n256"
SUITES = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
SET_TYPES = ["LH"]


def default_data_dir():
    explicit = os.environ.get("ASTRO_DATA_DIR")
    if explicit:
        return explicit
    root = os.environ.get("DATA_ROOT")
    return os.path.join(root, "camels") if root else "./camels_data"


def box_size(header):
    return float(np.atleast_1d(header["BoxSize"]).flat[0])


def natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def simulation_name(value, set_type):
    patterns={"LH":r"LH_(?:0|[1-9][0-9]{0,2})"}
    if not isinstance(value,str) or set_type not in patterns or not re.fullmatch(patterns[set_type],value):
        raise ValueError("invalid simulation name for the configured set")
    return value


def snapshot_number(value):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]{1,3}", str(value)) or not 0 <= int(value) <= 90:
        raise ValueError("snapshot must be an integer from 0 to 90")
    return int(value)


class PublicArchiveRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        origin = urllib.parse.urlsplit(BASE_URL)
        if ((target.scheme, target.netloc) != (origin.scheme, origin.netloc) or
                not target.path.startswith(origin.path + "/") or target.query or target.fragment or
                "%" in target.path or any(part in (".", "..") for part in target.path.split("/"))):
            raise ValueError("archive redirect leaves the public collection")
        return super().redirect_request(request, fp, code, message, headers, newurl)


class SessionCache:
    """Anchor the agent-visible cache inode; never follow links during host I/O."""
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


class BasicCamelsBlackBox:
    def __init__(self, data_dir=None, suites=None, set_types=None):
        self.cache = SessionCache(data_dir or default_data_dir())
        self.data_dir = str(self.cache.root)
        self.suites = list(suites) if suites else list(SUITES)
        self.set_types = list(set_types) if set_types else list(SET_TYPES)
        if any(suite not in SUITES for suite in self.suites) or any(x not in SET_TYPES for x in self.set_types):
            raise ValueError("unconfigured CAMELS suite or set")
        self.fetch_lock = threading.RLock()
        self.fetched = set()
        self.opener = urllib.request.build_opener(PublicArchiveRedirect())

    def check_suite(self, suite, set_type=None):
        if suite not in self.suites:
            raise ValueError(f"unknown suite {suite!r}, available suites: {self.suites}")
        if set_type is not None and set_type not in self.set_types:
            raise ValueError(f"unknown set {set_type!r}, available sets: {self.set_types}")

    def _path(self, relpath):
        if (not isinstance(relpath,str) or not relpath or relpath.startswith("/") or
                any(ord(c)<32 or c in "\\%?#" for c in relpath) or
                any(p in ("",".","..") for p in relpath.split("/"))):
            raise ValueError("invalid relative archive path")
        parts=relpath.split("/")
        if len(parts)==3 and parts[0]=="Parameters":
            suite=parts[1]
            matched=re.fullmatch(r"CosmoAstroSeed_"+re.escape(suite)+"_"+GENERATION+r"_(LH)\.txt",parts[2])
            if not matched:raise ValueError("unconfigured parameter table")
            self.check_suite(suite,matched[1]);return relpath
        if len(parts)!=6 or parts[0] not in ("Pk","FOF_Subfind","Sims") or parts[2]!=GENERATION:
            raise ValueError("path is outside configured public products")
        product,suite,_,set_type,simulation,name=parts
        self.check_suite(suite,set_type);simulation_name(simulation,set_type)
        if product=="Pk":
            matched=re.fullmatch(r"Pk_(m|c|g|s|bh)_z=(-?[0-9]+\.[0-9]{2})\.txt",name)
            if not matched or not math.isfinite(float(matched[2])):raise ValueError("invalid spectrum file")
        else:
            prefix="groups" if product=="FOF_Subfind" else "snapshot"
            matched=re.fullmatch(prefix+r"_([0-9]{3})\.hdf5",name)
            if not matched:raise ValueError("invalid catalog/snapshot file")
            snapshot_number(matched[1])
        return relpath

    def fetch(self, relpath):
        relative = self._path(relpath)
        with self.fetch_lock:
            if not self.cache.present(relative):
                with self.opener.open(f"{BASE_URL}/{relative}", timeout=600) as response:
                    expected = response.headers.get("Content-Length")
                    expected = int(expected) if expected is not None else None
                    if expected is not None and expected < 0:
                        raise OSError("archive returned an invalid Content-Length")
                    def chunks():
                        size = 0
                        while True:
                            chunk = response.read(1 << 20)
                            if not chunk: break
                            size += len(chunk)
                            yield chunk
                        if expected is not None and size != expected:
                            raise OSError("archive download does not match its Content-Length")
                    self.cache.write(relative, chunks())
            self.fetched.add(relative)
            return self.cache.path(relative)

    def open_cached(self, path):
        candidate = Path(path)
        if not candidate.is_absolute():
            raise ValueError("expected an absolute cache path")
        try:
            relative = str(candidate.relative_to(self.cache.root))
        except ValueError:
            raise ValueError("file is outside this session cache") from None
        self._path(relative)
        return self.cache.reader(relative)

    def list_suites(self):
        return {"suites": self.suites, "sets": self.set_types,
                "generation": GENERATION, "box_size_Mpc_h": 25.0}

    def list_simulations(self, suite, set_type):
        self.check_suite(suite,set_type)
        url=f"{BASE_URL}/FOF_Subfind/{suite}/{GENERATION}/{set_type}/"
        with self.opener.open(url,timeout=120) as response:html=response.read(1<<20).decode()
        candidates=set(re.findall(r'href="([^"/.]+)/"',html));names=[]
        for name in candidates:
            try:simulation_name(name,set_type)
            except ValueError:continue
            names.append(name)
        names.sort(key=natural_key)
        if not names:raise RuntimeError("public archive returned no configured simulations")
        return {"suite":suite,"set_type":set_type,"n_simulations":len(names),"simulations":names}

    def get_params(self, suite, set_type):
        self.check_suite(suite, set_type)
        path = self.fetch(f"Parameters/{suite}/CosmoAstroSeed_{suite}_{GENERATION}_{set_type}.txt")
        with self.open_cached(path) as source:
            columns = source.readline().decode().strip().lstrip("#").split()
            n_rows = sum(1 for line in source if line.strip())
        return {"path": path, "columns": columns, "n_simulations": n_rows,
                "note": "plain text, one row per simulation, first column is the simulation name"}

    def get_power_spectrum(self, suite, set_type, sim_name, ptype="m", redshift=0.0):
        self.check_suite(suite, set_type); simulation_name(sim_name, set_type)
        if ptype not in ("m", "c", "g", "s", "bh") or isinstance(redshift, bool):
            raise ValueError("unknown spectrum field or redshift")
        redshift = float(redshift)
        if not math.isfinite(redshift):
            raise ValueError("redshift must be finite")
        path = self.fetch(f"Pk/{suite}/{GENERATION}/{set_type}/{sim_name}/Pk_{ptype}_z={redshift:.2f}.txt")
        with self.open_cached(path) as source:
            k, pk = np.loadtxt(source, unpack=True)
        return {"path": path, "n_bins": int(len(k)), "columns": ["k [h/Mpc]", "P(k) [(Mpc/h)^3]"],
                "k_min": float(k.min()), "k_max": float(k.max())}

    def get_group_catalog(self, suite, set_type, sim_name, snapshot=90):
        self.check_suite(suite, set_type); simulation_name(sim_name, set_type); snapshot = snapshot_number(snapshot)
        path = self.fetch(f"FOF_Subfind/{suite}/{GENERATION}/{set_type}/{sim_name}/groups_{snapshot:03d}.hdf5")
        with self.open_cached(path) as source, h5py.File(source, "r") as catalog:
            for name in ("Header", "Group", "Subhalo"):
                if name in catalog and not isinstance(catalog.get(name, getlink=True), h5py.HardLink):
                    raise ValueError("catalog metadata must not follow HDF5 links")
            header = dict(catalog["Header"].attrs)
            group_fields = sorted(catalog["Group"].keys()) if "Group" in catalog else []
            subhalo_fields = sorted(catalog["Subhalo"].keys()) if "Subhalo" in catalog else []
        n_subhalos = header.get("Nsubgroups_Total", header.get("Nsubhalos_Total", -1))
        return {"path": path, "redshift": float(header["Redshift"]), "box_size_ckpc_h": box_size(header),
                "n_groups": int(header.get("Ngroups_Total", -1)), "n_subhalos": int(n_subhalos),
                "group_fields": group_fields, "subhalo_fields": subhalo_fields}

    def get_snapshot(self, suite, set_type, sim_name, snapshot=90):
        self.check_suite(suite, set_type); simulation_name(sim_name, set_type); snapshot = snapshot_number(snapshot)
        path = self.fetch(f"Sims/{suite}/{GENERATION}/{set_type}/{sim_name}/snapshot_{snapshot:03d}.hdf5")
        with self.open_cached(path) as source, h5py.File(source, "r") as snapshot_file:
            names = ["Header"] + [key for key in snapshot_file.keys() if key.startswith("PartType")]
            if any(not isinstance(snapshot_file.get(name, getlink=True), h5py.HardLink) for name in names):
                raise ValueError("snapshot metadata must not follow HDF5 links")
            header = dict(snapshot_file["Header"].attrs)
            part_types = sorted(key for key in snapshot_file.keys() if key.startswith("PartType"))
            fields = {name: sorted(snapshot_file[name].keys()) for name in part_types}
        return {"path": path, "redshift": float(header["Redshift"]), "box_size_ckpc_h": box_size(header),
                "n_particles_by_type": [int(n) for n in header["NumPart_Total"]], "particle_fields": fields}


MOUNT = "camels_data"
COMMANDS = ('list_suites', 'list_simulations', 'get_params', 'get_power_spectrum', 'get_group_catalog', 'get_snapshot')
VERIFIER_COMMANDS = COMMANDS + ("evaluate",)


def map_paths(value, src, dst):
    if isinstance(value, str): return value.replace(src, dst)
    if isinstance(value, dict): return {k: map_paths(v, src, dst) for k, v in value.items()}
    if isinstance(value, list): return [map_paths(v, src, dst) for v in value]
    return value


def publish_file(source, root, relative):
    """Publish from private cache through nofollow directory fds and atomic replace."""
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError("invalid archive destination")
    root.mkdir(exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parts[:-1]:
            try: os.mkdir(part, dir_fd=fd)
            except FileExistsError: pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd); fd = child
        temporary = ".publish-" + uuid.uuid4().hex
        out = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        try:
            with os.fdopen(out, "wb") as dst, open(source, "rb") as src:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            os.replace(temporary, relative.name, src_dir_fd=fd, dst_dir_fd=fd)
        finally:
            try: os.unlink(temporary, dir_fd=fd)
            except FileNotFoundError: pass
    finally: os.close(fd)


class Simulator:
    def __init__(self, export_dir, export_prefix, work_dir, suites=(), set_types=(), record_path="", bridge_key=""):
        self.workspace = Path(export_dir).resolve().parent
        self.work_dir = Path(work_dir).resolve()
        self.sim = BasicCamelsBlackBox(data_dir=str(self.work_dir / "private-archive"), suites=list(suites) or None,
                                       set_types=list(set_types) or None)
        self.prefix = export_prefix.rsplit("/", 1)[0] + "/" + MOUNT
        self.work_dir = Path(work_dir).resolve()
        self.bridge_key = bridge_key
        self.record_path = Path(record_path).absolute() if record_path else None
        self.record_cache = SessionCache(self.record_path.parent) if self.record_path else None
        self.lock = threading.Lock()
        self.record()

    def report(self, value):
        if isinstance(value,str) and value.startswith(self.sim.data_dir + "/"):
            source=Path(value).resolve(strict=True);base=Path(self.sim.data_dir).resolve()
            if not source.is_relative_to(base) or not source.is_file():raise ValueError("invalid archive output")
            relative=source.relative_to(base);publish_file(source,self.workspace/MOUNT,relative)
            return str(Path(self.prefix)/relative)
        if isinstance(value,dict):return {name:self.report(item) for name,item in value.items()}
        if isinstance(value,list):return [self.report(item) for item in value]
        return value

    def served(self, function, params):
        try:
            result = function(**params)
        except Exception as exc:
            message = str(exc).replace(self.sim.data_dir, self.prefix).replace(os.path.expanduser("~"), "~")
            raise RuntimeError(f"{type(exc).__name__}: {message}") from None
        finally:
            self.record()
        return self.report(result)

    def record(self):
        if self.record_cache is None: return
        with self.lock, self.sim.fetch_lock:
            names = sorted(self.sim.fetched)
            self.record_cache.write_text(self.record_path.name,
                                        json.dumps({"n_accessed": len(names), "files": names}, indent=2))

    def list_suites(self): return self.served(self.sim.list_suites, {})
    def list_simulations(self, suite, set_type):
        return self.served(self.sim.list_simulations, {"suite": suite, "set_type": set_type})
    def get_params(self, suite, set_type):
        return self.served(self.sim.get_params, {"suite": suite, "set_type": set_type})
    def get_power_spectrum(self, suite, set_type, sim_name, ptype='m', redshift=0.0):
        return self.served(self.sim.get_power_spectrum, dict(suite=suite, set_type=set_type, sim_name=sim_name, ptype=ptype, redshift=redshift))
    def get_group_catalog(self, suite, set_type, sim_name, snapshot=90):
        return self.served(self.sim.get_group_catalog, dict(suite=suite, set_type=set_type, sim_name=sim_name, snapshot=snapshot))
    def get_snapshot(self, suite, set_type, sim_name, snapshot=90):
        return self.served(self.sim.get_snapshot, dict(suite=suite, set_type=set_type, sim_name=sim_name, snapshot=snapshot))

    def evaluate(self, key, inputs):
        if (not self.bridge_key or not isinstance(key, str) or not secrets.compare_digest(key, self.bridge_key)):
            raise ValueError("request rejected")
        if inputs != {"mechanisms": "/workspace/mechanisms"}:
            raise ValueError("expected only /workspace/mechanisms")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        missing=[name for name in ("mechanism.md","mechanism.py","experiment.log") if not (self.workspace/"mechanisms"/name).is_file()]
        if missing:return {"submission_valid":False,"evaluation_complete":True,"pa_scores":{f"PA{i}":0.0 for i in range(1,11)},"missing_deliverables":missing}
        import sys
        sys.path.insert(0,str(tests))
        spec = importlib.util.spec_from_file_location("trusted_single_galaxy_evaluator", tests / "evaluate.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        with tempfile.TemporaryDirectory(prefix="evaluation-", dir=self.work_dir) as folder:
            output = Path(folder) / "results.json"
            evaluator.main(str(self.workspace / "mechanisms/mechanism.py"), str(output),
                           data_dir=str(Path(folder)/"private-archive"), image=os.environ["EUREKA_AGENT_IMAGE"],
                           archive_factory=lambda **kwargs: BasicCamelsBlackBox(**kwargs))
            return json.loads(output.read_text())
