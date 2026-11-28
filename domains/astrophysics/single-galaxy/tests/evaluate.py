import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import fire
import tempfile
from pathlib import Path
from mechanism_contract import ContractError, validate_source
from mechanism_sandbox import Sandbox, ContractFailure, SandboxInfrastructureError, _read_regular
import h5py
import numpy as np
from archive import BasicCamelsBlackBox

GEN = "L25n256"
GALAXY_MIN_STARS = 20
GALAXY_NEEDS_STELLAR_RADIUS = True
PER_SIM = 20
MAX_COEFFS = 10
ALLOWED_IMPORTS = ("numpy", "scipy")
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0

SNAPSHOT_FOR_Z = {0.0: 90, 1.0: 60, 2.0: 44, 3.0: 32}

SETTINGS = [
    {"suite": "IllustrisTNG", "z": 0.0, "refit": False, "pa": "PA1"},
    {"suite": "Astrid", "z": 0.0, "refit": True, "pa": "PA2"},
    {"suite": "SIMBA", "z": 0.0, "refit": True, "pa": "PA3"},
    {"suite": "Swift-EAGLE", "z": 0.0, "refit": True, "pa": "PA4"},
    {"suite": "IllustrisTNG", "z": 1.0, "refit": True, "pa": "PA5"},
    {"suite": "IllustrisTNG", "z": 2.0, "refit": True, "pa": "PA6"},
    {"suite": "IllustrisTNG", "z": 3.0, "refit": True, "pa": "PA7"},
    {"suite": "Astrid", "z": 1.0, "refit": True, "pa": "PA8"},
    {"suite": "Astrid", "z": 2.0, "refit": True, "pa": "PA9"},
    {"suite": "Astrid", "z": 3.0, "refit": True, "pa": "PA10"},
]





def normalized_score(r2):
    if r2 is None or not np.isfinite(r2):
        return 0.0
    return float(min(1.0, max(0.0, r2)))


OMEGA_M_COLUMNS = ["Omega_m", "Omega0", "Om"]
CALIBRATION_EDGES = np.linspace(0.1, 0.5, 9)


class UnavailableProperties(ValueError):
    def __init__(self, fields):
        self.fields = list(fields)
        super().__init__(f"declared properties are unavailable: {self.fields}")


def progress(label, done, total, t0, note=""):
    elapsed = time.time() - t0
    frac = done / total if total else 1.0
    filled = int(round(30 * frac))
    eta = elapsed * (1 - frac) / frac if frac > 0 else 0.0
    print(f"[{label}] |{'#' * filled}{'.' * (30 - filled)}| {done}/{total} "
          f"elapsed {elapsed:5.0f}s eta {eta:5.0f}s {note}", flush=True)


def call_with_timeout(fn, timeout, *args):
    start = time.time()
    return fn(*args), time.time() - start






class IsolatedMechanism:
    def __init__(self, path, image):
        source = _read_regular(Path(path), 1024*1024)
        self.declared = validate_source(source.decode())
        if not image: raise SandboxInfrastructureError("the agent SIF must be configured")
        self.temp = tempfile.TemporaryDirectory(prefix="single-galaxy-source-")
        self.path = Path(self.temp.name)/"mechanism.py"
        self.path.write_bytes(source)
        self.sandbox = Sandbox(Path(image))
        meta = self.sandbox.invoke(self.path, {"operation":"validate"}, max(7200,PREDICT_TIMEOUT))
        if meta != self.declared: raise ContractFailure("source interface changed during execution")
        self.PROPERTIES = tuple(meta["properties"])
        self.COEFFS = tuple(meta["coeffs"])

    def project(self, props):
        if any(name not in props for name in self.PROPERTIES):raise ContractFailure("a declared Subhalo field is missing")
        return {name:np.asarray(props[name],dtype=float).tolist() for name in self.PROPERTIES}

    def predict_omega_m(self, props, coeffs):
        values = self.project(props)
        result = self.sandbox.invoke(self.path,{"operation":"predict","props":values,"coeffs":list(coeffs)},max(7200,PREDICT_TIMEOUT))
        result = np.asarray(result,dtype=float)
        if result.shape != (len(next(iter(values.values()))),) or not np.all(np.isfinite(result)):
            raise ContractFailure("predict_omega_m must return finite shape (N,)")
        return result

    def fit_coeffs(self, props, omega_m, coeffs_init):
        result = self.sandbox.invoke(self.path,{"operation":"fit","props":self.project(props),
            "omega_m":np.asarray(omega_m,dtype=float).tolist(),"coeffs":list(coeffs_init)},max(7200,FIT_TIMEOUT))
        if (not isinstance(result,list) or len(result)!=len(self.COEFFS) or
            any(isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) for x in result)):
            raise ContractFailure("fit_coeffs changed coefficient count or returned invalid values")
        return result


def load_mechanism(mechanism_path, image=None):
    return IsolatedMechanism(mechanism_path, image or os.environ.get("EUREKA_AGENT_IMAGE")), [], []


def load_omega_m_table(bb, suite):
    path = bb.fetch(f"Parameters/{suite}/CosmoAstroSeed_{suite}_{GEN}_LH.txt")
    with open(path) as f:
        header = f.readline().strip().lstrip("#").split()
        column = next(i for i, name in enumerate(header) if name in OMEGA_M_COLUMNS)
        return {parts[0]: float(parts[column])
                for parts in (line.split() for line in f) if parts}


def select_simulations(table, n_sims):
    names = sorted(table, key=lambda s: (table[s], int(s.split("_")[1])))
    if n_sims >= len(names):
        return names
    picks = ((np.arange(n_sims) + 0.5) / n_sims * len(names)).astype(int)
    return [names[i] for i in sorted(set(picks.tolist()))]


def read_catalog(bb, relpath, properties, per_sim, rng, keep_catalogs):
    cached = os.path.exists(os.path.join(bb.data_dir, relpath))
    path = bb.fetch(relpath)
    try:
        with h5py.File(path, "r") as f:
            redshift = float(f["Header"].attrs["Redshift"])
            sub = f["Subhalo"]
            required = list(properties) + ["SubhaloLenType"]
            if GALAXY_NEEDS_STELLAR_RADIUS:
                required.append("SubhaloHalfmassRadType")
            missing = [p for p in required if p not in sub]
            if missing:
                raise UnavailableProperties(missing)
            keep = sub["SubhaloLenType"][:, 4] > GALAXY_MIN_STARS
            if GALAXY_NEEDS_STELLAR_RADIUS:
                keep &= sub["SubhaloHalfmassRadType"][:, 4] > 0
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                return None, None, redshift
            chosen = rng.permutation(idx)
            eval_idx = np.sort(chosen[:per_sim])
            fit_idx = np.sort(chosen[per_sim:2 * per_sim])
            fields = {p: sub[p][:] for p in properties}
        take = lambda sel: {p: v[sel] for p, v in fields.items()}
        return take(eval_idx), (take(fit_idx) if len(fit_idx) else None), redshift
    finally:
        if not keep_catalogs and not cached and os.path.exists(path):
            os.remove(path)


def prefetch(bb, suite, snapshot, sims, workers):
    todo = [f"FOF_Subfind/{suite}/{GEN}/LH/{sim}/groups_{snapshot:03d}.hdf5" for sim in sims]
    todo = [r for r in todo if not os.path.exists(os.path.join(bb.data_dir, r))]
    if not todo:
        return
    stopped = threading.Event()

    def pull(relpath):
        if stopped.is_set():
            return
        try:
            bb.fetch(relpath)
        except Exception as exc:
            stopped.set()
            raise SandboxInfrastructureError(f"catalog download failed: {relpath}") from exc

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, finished in enumerate(pool.map(pull, todo), 1):
            if done % 50 == 0 or done == len(todo):
                progress("prefetch", done, len(todo), t0,
                         f"{suite} snap {snapshot}, {workers} workers")


def gather(bb, suite, target_z, sims, properties, table, per_sim, seed, keep_catalogs):
    snapshot = SNAPSHOT_FOR_Z[target_z]
    rng = np.random.default_rng(seed)
    eval_parts, fit_parts = [], []
    eval_omega, fit_omega = [], []
    redshifts, skipped = [], 0
    t0 = time.time()
    label = f"{suite} z={target_z:g}"
    for i, sim in enumerate(sims):
        relpath = f"FOF_Subfind/{suite}/{GEN}/LH/{sim}/groups_{snapshot:03d}.hdf5"
        try:
            ev, ft, redshift = read_catalog(bb, relpath, properties, per_sim, rng,
                                            keep_catalogs)
        except UnavailableProperties:
            raise
        except Exception as exc:
            raise SandboxInfrastructureError(f"catalog could not be read: {suite}/{sim} snap {snapshot}") from exc
        redshifts.append(redshift)
        if ev is None:
            skipped += 1
            continue
        eval_parts.append(ev)
        eval_omega.append(np.full(len(next(iter(ev.values()))), table[sim]))
        if ft is not None:
            fit_parts.append(ft)
            fit_omega.append(np.full(len(next(iter(ft.values()))), table[sim]))
        if (i + 1) % 25 == 0 or (i + 1) == len(sims):
            progress(label, i + 1, len(sims), t0,
                     f"{sum(len(o) for o in eval_omega)} eval galaxies")
    if not eval_parts:
        raise RuntimeError(f"no usable simulations for {suite} z={target_z}")
    stack = lambda parts: {p: np.concatenate([q[p] for q in parts]) for p in properties}
    return {
        "eval_props": stack(eval_parts), "eval_omega": np.concatenate(eval_omega),
        "fit_props": stack(fit_parts) if fit_parts else None,
        "fit_omega": np.concatenate(fit_omega) if fit_omega else None,
        "snapshot": snapshot, "actual_z": float(np.median(redshifts)),
        "n_sims_used": len(eval_parts), "n_sims_skipped": skipped,
    }


def compute_metrics(pred, truth):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if pred.shape != truth.shape or not np.all(np.isfinite(pred)):
        return {"r2": None, "accuracy": None, "mae": None,
                "error": "predictions are not a finite array of one value per galaxy"}
    return {
        "r2": float(1 - np.mean((pred - truth) ** 2) / np.var(truth)),
        "accuracy": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "mae": float(np.mean(np.abs(pred - truth))),
    }


def calibration(pred, truth):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    curve = []
    for lo, hi in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        sel = (truth >= lo) & (truth < hi)
        if sel.sum() < 10:
            continue
        curve.append({"true_omega_m": round(float(0.5 * (lo + hi)), 3),
                      "n": int(sel.sum()),
                      "median_predicted": round(float(np.median(pred[sel])), 4),
                      "p16": round(float(np.percentile(pred[sel], 16)), 4),
                      "p84": round(float(np.percentile(pred[sel], 84)), 4)})
    return curve


def per_galaxy_check(mech, props, coeffs, pred, n_probe=32, seed=0, tolerance=1e-9):
    rng = np.random.default_rng(seed)
    n = len(pred)
    probe = rng.choice(n, size=min(n_probe, n), replace=False)
    fresh = np.asarray(mech.predict_omega_m(props,coeffs),dtype=float)
    reverse = {name:np.asarray(value)[::-1] for name,value in props.items()}
    reordered = np.asarray(mech.predict_omega_m(reverse,coeffs),dtype=float)[::-1]
    worst = max(float(np.max(np.abs(pred-fresh))),float(np.max(np.abs(pred-reordered))))
    for i in probe:
        alone = {name: np.asarray(value)[i:i + 1] for name, value in props.items()}
        one = np.asarray(mech.predict_omega_m(alone, coeffs), dtype=np.float64).reshape(-1)
        worst = max(worst, abs(float(one[0]) - float(pred[i])))
    return {"n_probed": int(len(probe)), "max_difference": worst,
            "passed": bool(worst <= tolerance)}


def evaluate_agent(mech, setting, data):
    result = {"refit": setting["refit"]}
    coeffs = list(mech.COEFFS)
    if setting["refit"]:
        if data["fit_props"] is None:
            raise RuntimeError("no galaxies available to recalibrate the constants")
        coeffs, seconds = call_with_timeout(mech.fit_coeffs, FIT_TIMEOUT, data["fit_props"],
                                            data["fit_omega"], list(mech.COEFFS))
        coeffs = [float(c) for c in coeffs]
        result["fit_seconds"] = round(seconds, 3)
        result["n_fit_galaxies"] = int(len(data["fit_omega"]))
    result["coeffs"] = [round(c, 8) for c in coeffs]
    pred, seconds = call_with_timeout(mech.predict_omega_m, PREDICT_TIMEOUT,
                                      data["eval_props"], coeffs)
    result["predict_seconds"] = round(seconds, 3)
    result["per_galaxy"] = per_galaxy_check(mech, data["eval_props"], coeffs, pred)
    if not result["per_galaxy"]["passed"]:
        raise ContractFailure("a galaxy's prediction depends on other galaxies or earlier calls")
    result.update(compute_metrics(pred, data["eval_omega"]))
    result["calibration"] = calibration(pred, data["eval_omega"])
    return result




def main(mechanism, output, data_dir=None, n_sims=1000, per_sim=PER_SIM, seed=0,
         keep_catalogs=True, workers=8, predict_timeout=None, fit_timeout=None, image=None, archive_factory=None):
    global PREDICT_TIMEOUT, FIT_TIMEOUT
    if predict_timeout is not None:
        PREDICT_TIMEOUT = max(7200.0,float(predict_timeout))
    if fit_timeout is not None:
        FIT_TIMEOUT = max(7200.0,float(fit_timeout))
    print(f"[eval] budgets: predict {PREDICT_TIMEOUT:.0f}s, fit {FIT_TIMEOUT:.0f}s", flush=True)
    mechanism_path = str(mechanism)
    all_pa = [s["pa"] for s in SETTINGS]
    report = {
        "mechanism_path": mechanism_path,
        "protocol": {
            "settings": "four CAMELS LH suites at z=0, and IllustrisTNG and Astrid at z=1, 2, 3",
            "galaxy_definition": f"SubhaloLenType[4] > {GALAXY_MIN_STARS} and SubhaloHalfmassRadType[4] > 0",
            "galaxies_per_simulation": per_sim,
            "n_simulations_requested": n_sims,
            "seed": seed,
            "constants": "submitted COEFFS on IllustrisTNG z=0; otherwise fit_coeffs on a disjoint galaxy sample",
            "metrics": "R2 against simulation Omega_m, clipped to [0,1]; RMSE and MAE are also reported",
        },
        "settings": [], "pa_scores": {},
    }

    if not os.path.exists(mechanism_path):
        report["error"] = "mechanism.py not found"
        print(f"[eval] ERROR: {mechanism_path} not found", flush=True)
    else:
        try:
            mech, blocking, problems = load_mechanism(mechanism_path,image)
        except SandboxInfrastructureError:
            raise
        except Exception:
            mech, blocking, problems = None, ["initialization/contract failed:\n" + traceback.format_exc()], []
        report["interface_problems"] = problems
        report["blocking_problems"] = blocking
        if mech is None or blocking:
            mech = None
            report["error"] = ("mechanism.py cannot be evaluated: "
                               + "; ".join(blocking))
            print(f"[eval] ERROR: {report['error']}", flush=True)

    if report.get("error") is None:
        bb = (archive_factory or BasicCamelsBlackBox)(data_dir=data_dir)
        properties = list(mech.PROPERTIES)
        for setting in SETTINGS:
            label = f"{setting['suite']} z={setting['z']:g}"
            print(f"[eval] {label} (refit={setting['refit']})", flush=True)
            entry = {"suite": setting["suite"], "z": setting["z"], "pa": setting["pa"]}
            try:
                table = load_omega_m_table(bb, setting["suite"])
                sims = select_simulations(table, n_sims)
                if workers > 1 and keep_catalogs:
                    prefetch(bb, setting["suite"], SNAPSHOT_FOR_Z[setting["z"]], sims,
                             workers)
                data = gather(bb, setting["suite"], setting["z"], sims, properties,
                              table, per_sim, seed, keep_catalogs)
            except UnavailableProperties as exc:
                if set(exc.fields) & {'SubhaloLenType', 'SubhaloHalfmassRadType'}:
                    raise SandboxInfrastructureError(f"required galaxy selection fields are missing in {label}") from exc
                entry.update(error=str(exc), score=0.0)
                report['settings'].append(entry)
                report['pa_scores'][setting['pa']] = 0.0
                continue
            except ContractFailure as exc:
                report["submission_valid"] = False
                report["error"] = str(exc)
                break
            except Exception as exc:
                raise SandboxInfrastructureError(f"evaluation inputs unavailable for {label}") from exc
            entry.update({
                "snapshot": data["snapshot"], "actual_z": round(data["actual_z"], 4),
                "n_sims_used": data["n_sims_used"], "n_sims_skipped": data["n_sims_skipped"],
                "n_eval_galaxies": int(len(data["eval_omega"])),
                "var_true_omega_m": round(float(np.var(data["eval_omega"])), 6),
            })
            try:
                entry["agent"] = evaluate_agent(mech, setting, data)
            except SandboxInfrastructureError:
                raise
            except Exception as exc:
                report["submission_valid"] = False
                report["error"] = str(exc)
                entry["agent"] = {"error":str(exc),"r2":None,"accuracy":None}
                report["settings"].append(entry)
                break
            entry["score"] = round(normalized_score(entry["agent"].get("r2")), 4)
            report["settings"].append(entry)
            report["pa_scores"][setting["pa"]] = entry["score"]
            a = entry["agent"]
            if a.get("r2") is not None:
                print(f"  agent    : r2={a['r2']:+.4f} accuracy={a['accuracy']:.4f} "
                      f"mae={a['mae']:.4f}  ({setting['pa']} score {entry['score']:.4f})",
                      flush=True)
            else:
                print(f"  agent    : no finite prediction ({setting['pa']} score 0)",
                      flush=True)

    if report.get("error"):
        report["submission_valid"] = False
        report["pa_scores"] = {pid:0.0 for pid in all_pa}
    report["evaluation_complete"] = True
    for pid in all_pa:
        report["pa_scores"].setdefault(pid, 0.0)
    report["pa_scores"] = {pid: report["pa_scores"][pid] for pid in all_pa}
    report["predictive_accuracy"] = round(
        float(np.mean([report["pa_scores"][pid] for pid in all_pa])), 4)
    report["predictive_accuracy_total"] = len(all_pa)

    out_path = str(output)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("=" * 64)
    print(f"[eval] predictive accuracy, the coefficient of determination of each criterion "
          f"floored at 0 and capped at 1: {json.dumps(report['pa_scores'])}")
    print(f"[eval] predictive accuracy: {report['predictive_accuracy']:.4f}"
          f"  (mean of {report['predictive_accuracy_total']} criteria, each 0-1)")
    if report.get("error"):
        print(f"[eval] no setting was evaluated: {report['error']}")
    print(f"[eval] results: {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    fire.Fire(main)
