import importlib
import json
import math
import secrets
import stat
import sys
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


PARAMETER_SETS = ("A", "B", "C", "C0", "C1", "C2")

POLARITY_VALUES = {"exc", "inh"}
STIMULUS_KINDS = {"pulse", "sine"}

MAX_DURATION_MS = 20000.0
MAX_AMPLITUDE_PA = 1000.0

READERS = frozenset({"cect.readers.SpreadsheetDataReader",
                     "cect.readers.UpdatedSpreadsheetDataReader2"})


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


def finite_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def validate_param_overrides(values):
    for key, value in values.items():
        if not isinstance(key, str) or not key or len(key) > 512:
            raise ValueError("bioparameter names must be bounded nonempty strings")
        if key == "custom_component_type_gate_overrides":
            raise ValueError("custom component definitions are outside this network API")
        if key == "mirrored_elec_conn_params":
            if not isinstance(value, dict):
                raise ValueError("mirrored_elec_conn_params must be a JSON object")
            if any(k in ("mirrored_elec_conn_params", "custom_component_type_gate_overrides") for k in value):
                raise ValueError("nested special parameter overrides are not supported")
            validate_param_overrides(value)
        elif isinstance(value, str):
            if len(value) > 256 or not re.fullmatch(
                    r"\s*[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?(?:\s*[A-Za-z][A-Za-z0-9_]*)?\s*", value):
                raise ValueError("bioparameter values must be bounded numerical unit strings")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            finite_number(value, "param_overrides." + key)
        else:
            raise ValueError("bioparameter values must be numerical values or unit strings")


class C302Simulator:
    def __init__(self, export_dir=".", export_prefix=None, work_dir=None):
        import c302

        self.c302 = c302
        self.export_dir = Path(export_dir).absolute()
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.export_fd = os.open(self.export_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.export_prefix = export_prefix or str(self.export_dir)
        self.work_dir = Path(work_dir or tempfile.mkdtemp(prefix="c302_sim_")).absolute()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if self.work_dir.is_symlink():
            os.close(self.export_fd)
            raise ValueError("simulator work directory cannot be a symlink")
        self.data_reader = c302.DEFAULT_DATA_READER
        if self.data_reader not in READERS:
            os.close(self.export_fd)
            raise RuntimeError("installed c302 default reader differs from the pinned protocol")
        self.neuron_names = None
        self.muscle_names = None

    def _export(self, filename, writer):
        """Anchor writes to the session directory inode, never to agent symlinks."""
        current = os.stat(self.export_dir, follow_symlinks=False)
        anchored = os.fstat(self.export_fd)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != (anchored.st_dev, anchored.st_ino):
            raise ValueError("session observations directory was replaced")
        try:
            previous = os.stat(filename, dir_fd=self.export_fd, follow_symlinks=False)
        except FileNotFoundError:
            previous = None
        if previous is not None and (not stat.S_ISREG(previous.st_mode) or previous.st_nlink != 1):
            raise ValueError("output must not be a symlink, hard link, directory or special file")
        temporary = ".export-" + secrets.token_hex(16) + ".tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=self.export_fd)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                writer(stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, filename, src_dir_fd=self.export_fd, dst_dir_fd=self.export_fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=self.export_fd)
            except FileNotFoundError:
                pass

    def close(self):
        if getattr(self, "export_fd", None) is not None:
            os.close(self.export_fd)
            self.export_fd = None

    def load_names(self):
        if self.neuron_names is None:
            cells, _ = self.c302.get_cell_names_and_connection(self.data_reader)
            _, muscles, _ = self.c302.get_cell_muscle_names_and_connection(self.data_reader)
            self.neuron_names = sorted(cells)
            self.muscle_names = sorted(muscles)
        return self.neuron_names, self.muscle_names

    def check_name(self, output_name):
        name = str(output_name)
        if name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name):
            raise ValueError("output_name must be a single safe name of at most 128 ASCII characters, excluding . and ..")
        return name

    def conn_record(self, conn):
        gap = "_GJ" in conn.synclass
        return {"pre": conn.pre_cell, "post": conn.post_cell,
                "kind": "gap_junction" if gap else "chemical",
                "neurotransmitter": None if gap else conn.synclass,
                "number": conn.number}

    def get_connectome(self, output_name="connectome"):
        name = self.check_name(output_name)
        cells, conns = self.c302.get_cell_names_and_connection(self.data_reader)
        _, muscles, muscle_conns = self.c302.get_cell_muscle_names_and_connection(
            self.data_reader)
        payload = {
            "neurons": sorted(cells),
            "muscles": sorted(muscles),
            "connections": [self.conn_record(c) for c in conns],
            "neuron_to_muscle_connections": [self.conn_record(c) for c in muscle_conns
                                             if c.post_cell in muscles],
        }
        self._export(f"{name}.json", lambda stream: stream.write(
            json.dumps(payload, indent=1, allow_nan=False).encode("utf-8")))
        return {"file": f"{self.export_prefix}/{name}.json",
                "n_neurons": len(payload["neurons"]),
                "n_muscles": len(payload["muscles"]),
                "n_connections": len(payload["connections"]),
                "n_neuron_to_muscle_connections":
                    len(payload["neuron_to_muscle_connections"])}

    def check_stimuli(self, stimuli, allowed):
        stimulated = set()
        for stim in stimuli:
            if not isinstance(stim, dict):
                raise ValueError("each stimulus must be a JSON object")
            kind = str(stim.get("kind", "pulse"))
            if kind not in STIMULUS_KINDS:
                raise ValueError(f"stimulus kind must be one of {sorted(STIMULUS_KINDS)}")
            required = {"cell", "delay_ms", "duration_ms", "amplitude_pa"}
            if kind == "sine":
                required = required | {"period_ms"}
            missing = required - set(stim)
            if missing:
                raise ValueError(f"{kind} stimulus missing fields: {sorted(missing)}")
            cell = str(stim["cell"])
            if cell not in allowed:
                raise ValueError(f"stimulated cell {cell!r} is not an included cell")
            for field in ("delay_ms", "duration_ms", "amplitude_pa", "period_ms", "phase_rad"):
                if field in stim:
                    finite_number(stim[field], "stimulus." + field)
            if float(stim["delay_ms"]) < 0 or float(stim["duration_ms"]) <= 0:
                raise ValueError("stimulus delay_ms must be >= 0 and duration_ms > 0")
            if abs(float(stim["amplitude_pa"])) > MAX_AMPLITUDE_PA:
                raise ValueError(f"stimulus |amplitude_pa| must be <= {MAX_AMPLITUDE_PA:g}")
            if kind == "sine" and float(stim["period_ms"]) <= 0:
                raise ValueError("sine stimulus period_ms must be > 0")
            stimulated.add(cell)
        return stimulated

    def simulate_network(self, cells=None, muscles=None, stimuli=None, parameter_set="C1",
                         duration=500.0, dt=0.05, save_every_ms=None,
                         remove_connections=None, keep_only_connections=None,
                         connection_number_override=None, connection_number_scaling=None,
                         connection_polarity_override=None, param_overrides=None,
                         data_reader=None, output_name="sim1"):
        name = self.check_name(output_name)
        parameter_set = str(parameter_set)
        if parameter_set not in PARAMETER_SETS:
            raise ValueError(f"parameter_set must be one of {list(PARAMETER_SETS)}")
        duration = finite_number(duration, "duration")
        dt = finite_number(dt, "dt")
        if not (0 < duration <= MAX_DURATION_MS):
            raise ValueError(f"duration (ms) must be in (0, {MAX_DURATION_MS:g}]")
        if not (0.01 <= dt <= 1.0):
            raise ValueError("dt (ms) must be in [0.01, 1.0]")
        save_every_ms = dt if save_every_ms is None else finite_number(save_every_ms, "save_every_ms")
        if save_every_ms < dt:
            raise ValueError("save_every_ms must be >= dt")

        cells = coerce(cells, "cells", list)
        muscles = coerce(muscles, "muscles", list) or []
        stimuli = coerce(stimuli, "stimuli", list) or []
        remove_connections = coerce(remove_connections, "remove_connections", list) or []
        keep_only_connections = coerce(keep_only_connections, "keep_only_connections",
                                       list) or []
        number_override = coerce(connection_number_override,
                                 "connection_number_override", dict)
        number_scaling = coerce(connection_number_scaling,
                                "connection_number_scaling", dict)
        polarity_override = coerce(connection_polarity_override,
                                   "connection_polarity_override", dict)
        param_overrides = coerce(param_overrides, "param_overrides", dict) or {}
        validate_param_overrides(param_overrides)
        reader = self.data_reader if data_reader is None else str(data_reader)
        if reader not in READERS:
            raise ValueError(f"data_reader must be one of {sorted(READERS)}")
        if reader != self.data_reader:
            cells_known, _ = self.c302.get_cell_names_and_connection(reader)
            _, muscles_known, _ = self.c302.get_cell_muscle_names_and_connection(reader)
            neuron_names, muscle_names = sorted(cells_known), sorted(muscles_known)
        else:
            neuron_names, muscle_names = self.load_names()

        if cells is not None:
            unknown = sorted(set(cells) - set(neuron_names))
            if unknown:
                raise ValueError(f"unknown neuron names in cells: {unknown}")
        unknown = sorted(set(muscles) - set(muscle_names))
        if unknown:
            raise ValueError(f"unknown muscle names in muscles: {unknown}")
        if number_override is not None:
            number_override = {k: finite_number(v, "connection_number_override") for k, v in number_override.items()}
        if number_scaling is not None:
            number_scaling = {k: finite_number(v, "connection_number_scaling") for k, v in number_scaling.items()}
        if polarity_override is not None:
            bad = {k: v for k, v in polarity_override.items() if v not in POLARITY_VALUES}
            if bad:
                raise ValueError(f"connection_polarity_override values must be one of "
                                 f"{sorted(POLARITY_VALUES)}, got {bad}")
        stimulated = self.check_stimuli(
            stimuli, (set(neuron_names) if cells is None else set(cells)) | set(muscles))

        # This directory is private host scratch, never named by the agent or exported.
        run_dir = Path(tempfile.mkdtemp(prefix="network-", dir=self.work_dir))
        try:
            return self._run_network(run_dir, name, parameter_set, reader, cells, muscles, stimuli,
                                     keep_only_connections, remove_connections, number_override,
                                     number_scaling, polarity_override, param_overrides, duration,
                                     dt, save_every_ms, stimulated)
        finally:
            shutil.rmtree(run_dir)

    def _run_network(self, run_dir, name, parameter_set, reader, cells, muscles, stimuli,
                     keep_only_connections, remove_connections, number_override,
                     number_scaling, polarity_override, param_overrides, duration,
                     dt, save_every_ms, stimulated):
        import neuroml.writers as writers
        from neuroml import SineGenerator
        from pyneuroml import pynml

        module = importlib.import_module(f"c302.parameters_{parameter_set}")
        params = module.ParameterisedModel()
        net_id = f"net_{name}"
        t0 = time.time()
        nml_doc = self.c302.generate(
            net_id, params, data_reader=reader,
            cells=list(cells) if cells is not None else None,
            muscles_to_include=list(muscles),
            cells_to_stimulate=[],
            conns_to_include=list(keep_only_connections),
            conns_to_exclude=list(remove_connections),
            conn_number_override=number_override,
            conn_number_scaling=number_scaling,
            conn_polarity_override=polarity_override,
            param_overrides=param_overrides,
            duration=duration, dt=dt,
            target_directory=str(run_dir), verbose=False,
        )
        net = nml_doc.networks[0]
        n_connections = (len(net.projections) + len(net.electrical_projections)
                         + len(net.continuous_projections))
        for stim in stimuli:
            cell = str(stim["cell"])
            delay = f"{float(stim['delay_ms'])}ms"
            length = f"{float(stim['duration_ms'])}ms"
            amplitude = f"{float(stim['amplitude_pa'])}pA"
            if str(stim.get("kind", "pulse")) == "pulse":
                self.c302.add_new_input(nml_doc, cell, delay, length, amplitude, params)
                continue
            n = 1 + sum(1 for s in nml_doc.sine_generators
                        if s.id.startswith(f"sine_{cell}_"))
            gen = SineGenerator(id=f"sine_{cell}_{n}", delay=delay, duration=length,
                                amplitude=amplitude, period=f"{float(stim['period_ms'])}ms",
                                phase=str(float(stim.get("phase_rad", 0.0))))
            nml_doc.sine_generators.append(gen)
            self.c302.append_input_to_nml_input_list(gen, nml_doc, cell, params)
        writers.NeuroMLWriter.write(nml_doc, str(run_dir / f"{net_id}.net.nml"))

        results = pynml.run_lems_with_jneuroml(
            f"LEMS_{net_id}.xml", exec_in_dir=str(run_dir), max_memory="4G",
            nogui=True, load_saved_data=True, verbose=False, exit_on_fail=False)
        if not isinstance(results, dict):
            raise RuntimeError(
                "the simulation failed to complete; this usually means the numerical "
                "integration became unstable for the chosen configuration (a smaller dt "
                "often fixes it) or the network was too large for the available memory")

        step = max(int(round(save_every_ms / dt)), 1)
        data = {"t": (np.asarray(results["t"], dtype=float) * 1000.0)[::step]}
        for key, series in results.items():
            if key == "t":
                continue
            parts = key.split("/")
            quantity = parts[-1]
            arr = np.asarray(series, dtype=np.float32)[::step]
            if quantity == "v":
                arr = arr * 1000.0
            data[f"{quantity}_{parts[0]}"] = arr
        self._export(f"{name}.npz", lambda stream: np.savez(stream, **data))

        units = {"t": "ms", "v_<CELL>": "mV"}
        for quantity in sorted({k.split("_")[0] for k in data
                                if k != "t" and not k.startswith("v_")}):
            units[f"{quantity}_<CELL>"] = "simulator native units"
        return {
            "file": f"{self.export_prefix}/{name}.npz",
            "arrays": {k: list(v.shape) for k, v in data.items()},
            "units": units,
            "parameter_set": parameter_set,
            "data_reader": reader,
            "n_param_overrides": len(param_overrides),
            "duration_ms": duration,
            "dt_ms": dt,
            "save_every_ms": save_every_ms,
            "n_cells_included": len([k for k in data if k.startswith("v_")]),
            "n_connections_included": n_connections,
            "stimulated": sorted(stimulated),
            "seconds": round(time.time() - t0, 1),
        }


class VerifierBridge:
    """Only a fresh verifier service receives a bridge key or evaluator endpoint."""
    def __init__(self, simulator, export_dir, work_dir, key):
        self.simulator = simulator
        self.workspace = Path(export_dir).parent.resolve()
        self.work_dir = Path(work_dir).resolve()
        self.key = key

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def evaluate(self, key, inputs):
        if not isinstance(key, str) or not secrets.compare_digest(key, self.key):
            raise ValueError("request rejected")
        if inputs != {"mechanisms": "/workspace/mechanisms"}:
            raise ValueError("expected only /workspace/mechanisms")
        tests = Path(os.environ["EUREKA_SESSION"]) / "tests"
        with tempfile.TemporaryDirectory(prefix="evaluation-", dir=self.work_dir) as folder:
            output = Path(folder) / "results.json"
            subprocess.run([sys.executable, str(tests / "evaluate.py"),
                            "--mechanism", str(self.workspace / "mechanisms/mechanism.py"),
                            "--output", str(output), "--image", os.environ["EUREKA_AGENT_IMAGE"]],
                           cwd=tests, check=True)
            return json.loads(output.read_text())


def Simulator(export_dir=".", export_prefix=None, work_dir=None, bridge_key=""):
    simulator = C302Simulator(export_dir, export_prefix, work_dir)
    return VerifierBridge(simulator, export_dir, simulator.work_dir, bridge_key) if bridge_key else simulator


COMMANDS = ("get_connectome", "simulate_network")
VERIFIER_COMMANDS = COMMANDS + ("evaluate",)
