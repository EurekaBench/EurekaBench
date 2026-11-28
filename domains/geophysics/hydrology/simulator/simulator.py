import functools
import importlib.util
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

def _trusted_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HBV = _trusted_module("hydrology_hbv", "../environment/hbv.py").HBV
load_weather = _trusted_module("hydrology_weather", "data.py").load_weather
gpu_policy = _trusted_module("hydrology_gpu", "gpu.py").gpu_policy

MAX_PARAMETER_SETS = 200000
MAX_DAYS = 20000


def coerce(value, name, kind):
    if value is None or isinstance(value, kind):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON: {exc}") from exc
        if isinstance(parsed, kind):
            return parsed
    raise ValueError(f"{name} must be a JSON {kind.__name__}")


class HBVSimulator:
    def __init__(self, export_dir=".", export_prefix=None, work_dir=None, bridge_key="",
                 expose_withheld=False, device=None, dtype="float64", weather_dir=None):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.export_prefix = export_prefix or str(self.export_dir)
        self.work_dir = Path(work_dir or tempfile.mkdtemp(prefix="hydrology-service-"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if self.work_dir.resolve().is_relative_to(self.export_dir.parent.resolve()):
            raise ValueError("service work directory must be outside the agent workspace")
        self.bridge_key = bridge_key
        self.lock = threading.RLock()
        self.dtype = {"float64": torch.float64, "float32": torch.float32}[dtype]
        self.device = device or gpu_policy(torch)["device"]
        d, self.weather_manifest = load_weather(weather_dir or Path(__file__).with_name("data"))
        ids = [str(x) for x in d["basin_id"]]
        withheld = set() if expose_withheld else set(self.weather_manifest["withheld_catchments"])
        keep = np.array([c not in withheld for c in ids], dtype=bool)
        self.catchments = [c for c, k in zip(ids, keep) if k]
        self.region = [str(x) for x, k in zip(d["huc"], keep) if k]
        self.index = {c: i for i, c in enumerate(self.catchments)}
        self.prcp = torch.tensor(d["prcp"][keep], dtype=self.dtype, device=self.device)
        self.pet = torch.tensor(d["pet"][keep], dtype=self.dtype, device=self.device)
        self.tmean = torch.tensor(d["tmean"][keep], dtype=self.dtype, device=self.device)
        self.day = np.array([f"{y:04d}-{m:02d}-{d:02d}" for y, m, d in d["dates"]])
        self.day_index = {date: i for i, date in enumerate(self.day)}
        self.model = HBV()
        self._output_fd = os.open(self.export_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def check_name(self, output_name):
        name = str(output_name)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name):
            raise ValueError("output_name must be a simple identifier of at most80 characters")
        return name

    def save_arrays(self, name, data):
        with tempfile.TemporaryDirectory(prefix="export-", dir=self.work_dir) as directory:
            staged = Path(directory) / name
            np.savez(staged, **data)
            os.replace(staged, name, dst_dir_fd=self._output_fd)

    def save_json(self, name, data):
        with tempfile.TemporaryDirectory(prefix="export-", dir=self.work_dir) as directory:
            staged = Path(directory) / name
            staged.write_text(json.dumps(data, indent=1))
            os.replace(staged, name, dst_dir_fd=self._output_fd)

    def span(self, start, end):
        i = 0 if start is None else self.day_index.get(str(start))
        j = len(self.day) if end is None else self.day_index.get(str(end))
        if i is None or j is None:
            raise ValueError(f"start and end must be dates YYYY-MM-DD between "
                             f"{self.day[0]} and {self.day[-1]}")
        if end is not None:
            j += 1
        if not 0 <= i < j <= len(self.day):
            raise ValueError("start must come before end")
        if j - i > MAX_DAYS:
            raise ValueError(f"a run may cover at most {MAX_DAYS} days")
        return i, j

    def names_for(self, catchment, n_sets):
        parsed = catchment
        if isinstance(parsed, str) and parsed.strip().startswith("["):
            parsed = coerce(parsed, "catchment", list)
        names = [str(parsed)] if isinstance(parsed, str) else [str(c) for c in parsed]
        unknown = sorted({c for c in names if c not in self.index})
        if unknown:
            raise ValueError(f"unknown catchments: {unknown[:10]}")
        if len(names) == 1:
            names = names * n_sets
        if len(names) != n_sets:
            raise ValueError(f"catchment holds {len(names)} entries and parameters "
                             f"{n_sets}; give one catchment or one per parameter set")
        return names

    def parameter_table(self, parameters):
        sets = coerce(parameters, "parameters", list)
        if sets is None:
            raise ValueError("parameters is required")
        if sets and not isinstance(sets[0], (list, dict)):
            sets = [sets]
        if not sets:
            raise ValueError("parameters is empty")
        if len(sets) > MAX_PARAMETER_SETS:
            raise ValueError(f"at most {MAX_PARAMETER_SETS} parameter sets per call")
        table = np.zeros((len(sets), len(HBV.PARAM_NAMES)))
        for r, item in enumerate(sets):
            if isinstance(item, dict):
                missing = sorted(set(HBV.PARAM_NAMES) - set(item))
                extra = sorted(set(item) - set(HBV.PARAM_NAMES))
                if missing or extra:
                    raise ValueError(f"a parameter set is missing {missing} and holds "
                                     f"unknown entries {extra}")
                values = [item[name] for name in HBV.PARAM_NAMES]
            else:
                if len(item) != len(HBV.PARAM_NAMES):
                    raise ValueError(f"a parameter set holds {len(item)} values, "
                                     f"{len(HBV.PARAM_NAMES)} expected in the order "
                                     f"{HBV.PARAM_NAMES}")
                values = list(item)
            try:
                table[r] = [float(v) for v in values]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"parameter set {r} is not numeric: {exc}") from exc
        if not np.all(np.isfinite(table)):
            raise ValueError("every parameter has to be a finite number")
        for name in HBV.POSITIVE:
            if np.any(table[:, HBV.PARAM_NAMES.index(name)] <= 0):
                raise ValueError(f"{name} has to be greater than zero")
        return table

    def list_catchments(self, output_name="catchments"):
        name = self.check_name(output_name)
        payload = {"n_catchments": len(self.catchments),
                   "record": {"start": str(self.day[0]), "end": str(self.day[-1]),
                              "days": int(len(self.day)), "time_step": "1 day"},
                   "catchments": [{"catchment": c, "region": r}
                                  for c, r in zip(self.catchments, self.region)]}
        self.save_json(f"{name}.json", payload)
        return {"file": f"{self.export_prefix}/{name}.json",
                "n_catchments": payload["n_catchments"], "record": payload["record"]}

    def get_forcing(self, catchment, start=None, end=None, output_name="forcing"):
        name = self.check_name(output_name)
        parsed = catchment
        if isinstance(parsed, str) and parsed.strip().startswith("["):
            parsed = coerce(parsed, "catchment", list)
        names = self.names_for(catchment, 1 if isinstance(parsed, str) else len(parsed))
        i, j = self.span(start, end)
        rows = [self.index[c] for c in names]
        data = {"catchment": np.array(names), "date": self.day[i:j]}
        for key, tensor in (("prcp", self.prcp), ("pet", self.pet),
                            ("tmean", self.tmean)):
            data[key] = tensor[rows, i:j].to(torch.float32).cpu().numpy()
        self.save_arrays(f"{name}.npz", data)
        return {"file": f"{self.export_prefix}/{name}.npz", "catchments": names,
                "start": str(self.day[i]), "end": str(self.day[j - 1]),
                "days": int(j - i),
                "arrays": {k: list(np.shape(v)) for k, v in data.items()},
                "units": {"prcp": "mm/day", "pet": "mm/day", "tmean": "degC"}}

    def run(self, parameters, catchment, start=None, end=None, initial_states=None,
            save_states=False, output_name="run1"):
        name = self.check_name(output_name)
        table = self.parameter_table(parameters)
        names = self.names_for(catchment, table.shape[0])
        i, j = self.span(start, end)
        initial_states = coerce(initial_states, "initial_states", dict)
        if initial_states:
            unknown = sorted(set(initial_states) - set(HBV.INITIAL_STATES))
            if unknown:
                raise ValueError(f"unknown initial states: {unknown}; the storages are "
                                 f"{list(HBV.STORAGES)}")
        # Bound the cross-product before allocating forcing/state tensors. The two
        # individually permitted dimensions must not turn one request into an OOM.
        working_bytes = table.shape[0] * (j - i) * 8 * (8 + (15 if save_states else 0))
        if working_bytes > 4 * 1024 ** 3:
            raise ValueError("request exceeds the 4 GiB working-array bound; split the parameter batch or date span")
        if initial_states:
            try:
                if not all(np.isfinite(float(v)) for v in initial_states.values()):
                    raise ValueError("initial states must be finite")
            except (TypeError, ValueError) as exc:
                raise ValueError("initial states must be finite numbers") from exc
        rows = [self.index[c] for c in names]
        par = {n: torch.tensor(table[:, k], dtype=self.dtype, device=self.device)
               for k, n in enumerate(HBV.PARAM_NAMES)}
        t0 = time.time()
        with torch.no_grad():
            out = self.model.simulate(self.prcp[rows, i:j], self.pet[rows, i:j],
                                      self.tmean[rows, i:j], par,
                                      initial_states=initial_states,
                                      collect_states=bool(save_states))
        data = {"catchment": np.array(names), "date": self.day[i:j],
                "parameter_order": np.array(HBV.PARAM_NAMES), "parameters": table,
                "streamflow": out["streamflow"].to(torch.float32).cpu().numpy()}
        if save_states:
            for k in HBV.STORAGES + HBV.FLUXES:
                data[k] = out["states"][k].to(torch.float32).cpu().numpy()
        for k in HBV.STORAGES:
            data[f"final_{k}"] = out["final"][k].to(torch.float32).cpu().numpy()
        self.save_arrays(f"{name}.npz", data)
        return {"file": f"{self.export_prefix}/{name}.npz",
                "n_parameter_sets": int(table.shape[0]),
                "catchments": sorted(set(names)), "start": str(self.day[i]),
                "end": str(self.day[j - 1]), "days": int(j - i),
                "arrays": {k: list(np.shape(v)) for k, v in data.items()},
                "units": {"streamflow": "mm/day"},
                "seconds": round(time.time() - t0, 2)}


    def evaluate(self, key, inputs):
        if not isinstance(key, str) or not self.bridge_key or not secrets.compare_digest(key, self.bridge_key):
            raise ValueError("request rejected")
        if not isinstance(inputs, dict) or inputs != {"mechanisms": "/workspace/mechanisms"}:
            raise ValueError("unexpected evaluation input")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        out = self.work_dir / "evaluation"
        with self.lock:
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir()
            command = [sys.executable, str(tests / "evaluate.py"), "--mechanism",
                       str(self.export_dir.parent / "mechanisms/mechanism.py"), "--output", str(out / "results.json"),
                       "--image", os.environ["EUREKA_AGENT_IMAGE"]]
            code = subprocess.run(command, cwd=tests, timeout=172800).returncode
            if code or not (out / "results.json").is_file():
                raise RuntimeError(f"hydrology evaluation failed with code{code}; see the simulator log")
            return json.loads((out / "results.json").read_text())


COMMANDS = ("list_catchments", "get_forcing", "run")
VERIFIER_COMMANDS = COMMANDS + ("evaluate",)


def _serialized(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


for _method in COMMANDS:
    setattr(HBVSimulator, _method, _serialized(getattr(HBVSimulator, _method)))
Simulator = HBVSimulator
