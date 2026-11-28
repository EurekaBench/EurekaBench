import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fire
import h5py
import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
GEN = "L25n256"
SNAPSHOTS = list(range(44, 91, 2))
MIN_SNAPSHOTS = 20
GRAV_G = 6.6743e-11
LIGHT_C = 2.99792458e8
MSUN_KG = 1.98892e30
MPC_M = 3.0857e22
F_REF = 1.0 / (365.25 * 86400.0)
Q_CENTER = 0.33
Q_SIGMA_DEX = 0.5
PTA_MEASUREMENT = {
    "amplitude": 2.4e-15, "err_plus": 0.7e-15, "err_minus": 0.6e-15,
    "reference_frequency": "1/yr", "source": "NANOGrav 15-year data set",
}
trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def progress(label, done, total, t0, note=""):
    elapsed = time.time() - t0
    frac = done / total if total else 1.0
    filled = int(round(30 * frac))
    eta = elapsed * (1 - frac) / frac if frac > 0 else 0.0
    print(f"[{label}] |{'#' * filled}{'.' * (30 - filled)}| {done}/{total} "
          f"elapsed {elapsed:5.0f}s eta {eta:5.0f}s {note}", flush=True)


def mass_ratio_factor():
    q = np.linspace(1e-4, 1.0, 20000)
    p = np.exp(-0.5 * ((np.log10(q) - np.log10(Q_CENTER)) / Q_SIGMA_DEX) ** 2) / q
    p /= trapezoid(p, q)
    return float(trapezoid(p * (q ** 3 / (1 + q)) ** (1.0 / 3.0), q))


def catalog_relpath(suite, set_type, sim, snap):
    return f"FOF_Subfind/{suite}/{GEN}/{set_type}/{sim}/groups_{snap:03d}.hdf5"


def snapshot_term(path):
    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        redshift = float(header["Redshift"])
        hubble = float(header["HubbleParam"])
        box_mpc = float(header["BoxSize"]) / 1e3 / hubble
        bh = f["Subhalo"]["SubhaloBHMass"][:] if "Subhalo" in f else np.zeros(0)
    masses = bh[bh > 0].astype(np.float64) * 1e10 / hubble
    return redshift, float(np.sum(masses ** (5.0 / 3.0))) / box_mpc ** 3


def measure_raw_amplitude(bb, suite, set_type, sim, qfac):
    redshifts, terms = [], []
    for snap in SNAPSHOTS:
        try:
            z, s = snapshot_term(bb.fetch(catalog_relpath(suite, set_type, sim, snap)))
        except Exception as exc:
            print(f"  [skip snap] {suite}/{set_type}/{sim} snap {snap}: {exc}", flush=True)
            continue
        redshifts.append(z)
        terms.append(s)
    if len(terms) < MIN_SNAPSHOTS:
        raise RuntimeError(f"only {len(terms)} usable snapshots")
    z = np.array(redshifts)
    s = np.array(terms)
    order = np.argsort(z)
    integral = trapezoid(s[order] * (1 + z[order]) ** (-1.0 / 3.0), z[order])
    dens_si = qfac * integral * MSUN_KG ** (5.0 / 3.0) / MPC_M ** 3
    pref = 4 * GRAV_G ** (5.0 / 3.0) / (3 * np.pi ** (1.0 / 3.0) * LIGHT_C ** 2) \
        * F_REF ** (-4.0 / 3.0)
    return float(np.sqrt(pref * dens_si))


def prefetch(bb, jobs, workers):
    if workers <= 1:
        return

    def pull(relpath):
        try:
            bb.fetch(relpath)
        except Exception as exc:
            print(f"  [prefetch failed] {relpath}: {exc}", flush=True)

    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(pull, jobs):
            done += 1
            if done % 200 == 0 or done == len(jobs):
                progress("prefetch", done, len(jobs), t0, "catalogs")


MAX_STATISTICS = 8
MAX_COEFFS = 10
ALLOWED_IMPORTS = ("numpy", "scipy")
STATS_TIMEOUT = 7200.0
PREDICT_TIMEOUT = 7200.0
FIT_TIMEOUT = 7200.0
IMPORT_TIMEOUT = 7200.0

FIDUCIAL = {"omega_m": 0.3, "omega_b": 0.049, "sigma_8": 0.8,
            "hubble": 0.6711, "ns": 0.9624}
PARAM_ALIASES = {
    "omega_m": ("Omega0", "Omega_m", "Om"),
    "sigma_8": ("sigma8", "sigma_8"),
    "omega_b": ("OmegaBaryon", "Omega_b"),
    "hubble": ("HubbleParam", "h"),
    "ns": ("n_s", "ns"),
}
PARAM_NAMES = list(FIDUCIAL)

SETTINGS = [
    {"suite": "SIMBA", "set": "1P", "refit": False, "pa": "PA1"},
    {"suite": "SIMBA", "set": "CV", "refit": False, "pa": "PA2"},
    {"suite": "SIMBA", "set": "1P", "refit": True, "fit_on": ("SIMBA", "CV"),
     "pa": "PA3"},
]
PA_IDS = ["PA1", "PA2", "PA3"]

PAPER_REPORTED = {
    "reference_study": "arXiv:2602.15938",
    "pta_measurement": PTA_MEASUREMENT,
    "fiducial_deficit": "the fiducial IllustrisTNG, MillenniumTNG and Simba models "
                        "under-predict the NANOGrav 15-yr amplitude by about a "
                        "factor of two (A_GWB 1.1e-15 to 1.5e-15 across 35-500 "
                        "Mpc/h boxes)",
    "feedback_variations": "feedback variants change the amplitude by up to a "
                           "factor of 2 for the Simba 50 Mpc/h variant boxes and "
                           "up to a factor of 10 for CAMELS extreme feedback "
                           "variations",
    "cosmic_variance": "at 25 Mpc/h cosmic variance gives a 2-sigma deviation of "
                       "about 0.1 dex in the predicted amplitude",
}











def _trusted_module(name):
    if name not in ("mechanism_contract", "mechanism_sandbox"):
        raise ValueError("unknown trusted evaluator component")
    spec = importlib.util.spec_from_file_location("agwb_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_contract = _trusted_module("mechanism_contract")
_sandbox = _trusted_module("mechanism_sandbox")
validate_source = _contract.validate_source
Sandbox, ContractFailure = _sandbox.Sandbox, _sandbox.ContractFailure
SandboxInfrastructureError = _sandbox.SandboxInfrastructureError


def _archive_factory(**kwargs):
    from archive import BasicCamelsBlackBox
    return BasicCamelsBlackBox(**kwargs)


def bounded_timeout(value, default):
    value = default if value is None else float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("evaluation timeout must be positive and finite")
    return max(7200.0, value)


def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:json_value(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [json_value(v) for v in value]
    return value


class Mechanism:
    """Trusted input-only proxy. No submitted callable enters scorer memory."""
    def __init__(self, path, metadata, sandbox, snapshot=None):
        self.path, self.sandbox, self.snapshot = Path(path), sandbox, snapshot
        self.PROPERTIES = tuple(metadata["properties"])
        self.STATISTICS = tuple(metadata["statistics"])
        self.COEFFS = tuple(metadata["coeffs"])

    def close(self):
        if self.snapshot is not None:
            self.snapshot.cleanup()
            self.snapshot = None

    def invoke(self, operation, payload, timeout):
        request = {"operation":operation, **json_value(payload)}
        return self.sandbox.invoke(self.path, request, timeout)

    def compute_statistics(self, props, params):
        payload = {"props":props,"params":params}
        first = self.invoke("statistics",payload,STATS_TIMEOUT)
        second = self.invoke("statistics",payload,STATS_TIMEOUT)
        if not np.array_equal(first,second):
            raise ContractFailure("compute_statistics changes across fresh identical calls")
        result=np.asarray(first,dtype=float)
        if result.shape!=(len(self.STATISTICS),) or not np.all(np.isfinite(result)):
            raise ContractFailure("compute_statistics must return one finite value per statistic")
        return result

    def predict_agwb(self, stats, redshifts, params, coeffs):
        result=self.invoke("predict",{"stats":stats,"redshifts":redshifts,"params":params,"coeffs":coeffs},PREDICT_TIMEOUT)
        result=np.asarray(result,dtype=float)
        if result.shape!=(len(stats),) or not np.all(np.isfinite(result)) or np.any(result<=0):
            raise ContractFailure("predict_agwb must return finite positive shape (n_sims,)")
        return result

    def fit_coeffs(self, stats, redshifts, params, agwb, coeffs_init):
        payload={"stats":stats,"redshifts":redshifts,"params":params,"agwb":agwb,"coeffs":coeffs_init}
        first=self.invoke("fit",payload,FIT_TIMEOUT)
        second=self.invoke("fit",payload,FIT_TIMEOUT)
        if (not isinstance(first,list) or len(first)!=len(self.COEFFS)
                or len(first)>MAX_COEFFS or any(type(x) not in (float,int) or not np.isfinite(x) for x in first)):
            raise ContractFailure("fit_coeffs must return the same finite coefficient count")
        if not np.array_equal(first,second):
            raise ContractFailure("fit_coeffs changes across fresh identical calls")
        return [float(x) for x in first]


def call_with_timeout(fn, timeout, *args):
    # The callable is a fixed trusted data proxy. Its sandbox enforces timeout.
    if not isinstance(getattr(fn,"__self__",None),Mechanism):
        raise ValueError("only isolated Mechanism proxy methods may be invoked")
    started=time.monotonic()
    result=fn(*args)
    return result,time.monotonic()-started


def load_mechanism(path, sandbox):
    import tempfile
    try:
        source=_sandbox._read_regular(Path(path),_contract.MAX_SOURCE_BYTES)
        metadata=validate_source(source.decode("utf-8"))
    except (OSError,ValueError,UnicodeError) as error:
        raise ContractFailure(f"invalid mechanism.py: {error}") from error
    snapshot=tempfile.TemporaryDirectory(prefix="agwb-submission-")
    frozen=Path(snapshot.name)/"mechanism.py"
    try:
        frozen.write_bytes(source);frozen.chmod(0o400)
        observed=sandbox.invoke(frozen,{"operation":"validate"},IMPORT_TIMEOUT)
        if observed!=metadata:raise ContractFailure("initialization changed literal declarations")
        return Mechanism(frozen,metadata,sandbox,snapshot)
    except BaseException:
        snapshot.cleanup()
        raise


def load_params_table(bb, suite, set_type):
    path = bb.fetch(f"Parameters/{suite}/CosmoAstroSeed_{suite}_{GEN}_{set_type}.txt")
    with open(path) as f:
        columns = f.readline().strip().lstrip("#").split()
        rows = {}
        for line in f:
            parts = line.split()
            if parts:
                rows[parts[0]] = dict(zip(columns[1:], parts[1:]))
    return rows


def cosmo_params(row):
    out = {}
    for name in PARAM_NAMES:
        for alias in PARAM_ALIASES[name]:
            if alias in row:
                out[name] = float(row[alias])
                break
        else:
            out[name] = FIDUCIAL[name]
    return out


def sim_statistics(bb, suite, set_type, sim, properties, mech, cosmo, timing):
    redshifts, vectors = [], []
    for snap in SNAPSHOTS:
        path = bb.fetch(catalog_relpath(suite, set_type, sim, snap))
        with h5py.File(path, "r") as f:
            redshift = float(f["Header"].attrs["Redshift"])
            sub = f["Subhalo"] if "Subhalo" in f else None
            missing = [p for p in properties
                       if sub is None or p not in sub]
            if missing:
                raise ContractFailure(f"fields {missing} are not in this catalogue")
            props = {p: sub[p][:] for p in properties}
        params = dict(cosmo)
        params["redshift"] = redshift
        vec, seconds = call_with_timeout(mech.compute_statistics, STATS_TIMEOUT,
                                         props, params)
        timing["max_stats_seconds"] = max(timing["max_stats_seconds"], seconds)
        vec = np.asarray(vec, dtype=np.float64).reshape(-1)
        if len(vec) != len(mech.STATISTICS):
            raise RuntimeError(f"compute_statistics returned {len(vec)} values for "
                               f"{len(mech.STATISTICS)} STATISTICS")
        redshifts.append(redshift)
        vectors.append(vec)
    return np.array(redshifts), np.array(vectors)


def gather(bb, suite, set_type, mech, k_amp, qfac, timing, retries=2):
    table = load_params_table(bb, suite, set_type)
    names = list(table)
    properties = list(dict.fromkeys(mech.PROPERTIES))
    collected, failures, redshift_grid = {}, {}, None
    label = f"{suite} {set_type}"
    for attempt in range(retries + 1):
        pending = [s for s in names if s not in collected]
        if not pending:
            break
        if attempt > 0:
            print(f"  [retry {attempt}] {label}: {len(pending)} simulations "
                  f"failed, trying again", flush=True)
        t0 = time.time()
        for i, sim in enumerate(pending):
            cosmo = cosmo_params(table[sim])
            try:
                zs, vecs = sim_statistics(bb, suite, set_type, sim, properties,
                                          mech, cosmo, timing)
                raw = measure_raw_amplitude(bb, suite, set_type, sim, qfac)
                if redshift_grid is None:
                    redshift_grid = zs
                elif not np.allclose(zs, redshift_grid, atol=2e-2):
                    raise RuntimeError("snapshot redshifts deviate from the grid")
            except (ContractFailure,SandboxInfrastructureError):
                raise
            except Exception as exc:
                failures[sim] = f"{type(exc).__name__}: {exc}"
                print(f"  [skip] {suite}/{set_type}/{sim}: {failures[sim]}",
                      flush=True)
                continue
            failures.pop(sim, None)
            collected[sim] = (vecs, raw * k_amp, cosmo)
            if (i + 1) % 20 == 0 or (i + 1) == len(pending):
                progress(label, i + 1, len(pending), t0,
                         f"{len(collected)} usable")
    kept = [s for s in names if s in collected]
    if len(kept) != len(names):
        raise RuntimeError(f"incomplete archive data for {suite} {set_type}: {len(kept)}/{len(names)} usable simulations; {failures}")
    return {
        "stats": np.array([collected[s][0] for s in kept]),
        "redshifts": redshift_grid,
        "params": {name: np.array([collected[s][2][name] for s in kept])
                   for name in PARAM_NAMES},
        "truth": np.array([collected[s][1] for s in kept]),
        "sims": kept,
        "n_skipped": len(names) - len(kept),
        "skipped": [{"sim": s, "reason": failures[s]} for s in names
                    if s in failures],
    }


def compute_metrics(pred, truth):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if pred.shape != truth.shape or not np.all(np.isfinite(pred)) or np.any(pred <= 0):
        return {"r2_log10": None, "rmse_dex": None,
                "error": "predictions are not a finite positive array of one value "
                         "per simulation"}
    lp, lt = np.log10(pred), np.log10(truth)
    return {
        "r2_log10": float(1 - np.mean((lp - lt) ** 2) / np.var(lt)),
        "rmse_dex": float(np.sqrt(np.mean((lp - lt) ** 2))),
        "mae_dex": float(np.mean(np.abs(lp - lt))),
    }


def per_sim_check(mech, data, coeffs, pred, n_probe=8, seed=0, rtol=1e-9):
    def run(stats,params):return np.asarray(mech.predict_agwb(stats,data["redshifts"],params,coeffs),dtype=float)
    repeated=run(data["stats"],data["params"])
    if not np.array_equal(pred,repeated):raise ContractFailure("predict_agwb changes across fresh identical calls")
    reverse=run(data["stats"][::-1],{k:v[::-1] for k,v in data["params"].items()})
    if not np.allclose(pred,reverse[::-1],rtol=rtol,atol=0):raise ContractFailure("predict_agwb depends on simulation order")
    doubled=run(np.repeat(data["stats"],2,axis=0),{k:np.repeat(v,2) for k,v in data["params"].items()})
    if not np.allclose(np.repeat(pred,2),doubled,rtol=rtol,atol=0):raise ContractFailure("predict_agwb depends on duplicate/batch size")
    rng=np.random.default_rng(seed);probe=rng.choice(len(pred),size=min(n_probe,len(pred)),replace=False);worst=0.
    for i in probe:
        one=run(data["stats"][i:i+1],{k:v[i:i+1] for k,v in data["params"].items()})
        worst=max(worst,abs(float(one[0])-float(pred[i]))/max(abs(float(pred[i])),1e-300))
    if worst>rtol:raise ContractFailure("predict_agwb depends on other simulations")
    return {"n_probed":int(len(probe)),"max_relative_difference":worst,"passed":True,"fresh_replay":True,"full_reversal":True,"duplication":True,"coverage":"sampled singletons; not a formal proof"}


def truth_context(data):
    truth = data["truth"]
    out = {
        "n_sims": int(len(truth)),
        "truth_median": float(np.median(truth)),
        "truth_min": float(truth.min()),
        "truth_max": float(truth.max()),
        "truth_spread_factor": float(truth.max() / truth.min()),
        "deficit_factor_vs_pta": float(PTA_MEASUREMENT["amplitude"] / np.median(truth)),
    }
    lt = np.log10(truth)
    out["truth_2sigma_dex"] = float(np.percentile(lt, 84) - np.percentile(lt, 16))
    return out


def evaluate_agent(mech, setting, data, fit_data):
    result={"refit":setting["refit"]};coeffs=list(mech.COEFFS)
    if setting["refit"]:
        if fit_data is None:raise RuntimeError("trusted CV fit dataset is missing")
        coeffs,seconds=call_with_timeout(mech.fit_coeffs,FIT_TIMEOUT,fit_data["stats"],fit_data["redshifts"],fit_data["params"],fit_data["truth"],list(mech.COEFFS))
        result.update(fit_seconds=round(seconds,3),n_fit_simulations=len(fit_data["truth"]))
    result["coeffs"]=[round(float(x),10) for x in coeffs]
    pred,seconds=call_with_timeout(mech.predict_agwb,PREDICT_TIMEOUT,data["stats"],data["redshifts"],data["params"],coeffs)
    result["predict_seconds"]=round(seconds,3)
    result["per_simulation"]=per_sim_check(mech,data,coeffs,pred)
    result.update(compute_metrics(pred,data["truth"]))
    return result


def pa_score(metrics):
    r2 = metrics.get("r2_log10")
    if r2 is None or not np.isfinite(r2):
        return 0.0
    return round(max(0.0, min(1.0, float(r2))), 4)


def submission_errors(folder):
    """Reject missing files, symlinks, special files and oversized artifacts."""
    import stat
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        return ["submission must be a real directory"]
    failures, total = [], 0
    for name in ("mechanism.md", "mechanism.py", "experiment.log"):
        path = folder / name
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
                failures.append(f"missing, empty or unsafe {name}")
        except OSError:
            failures.append(f"missing or unreadable {name}")
    for path in folder.rglob("*"):
        try:
            info = path.lstat()
        except OSError:
            failures.append("submission changed or contains an unreadable path")
            continue
        if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            failures.append("submission contains symbolic links or special files")
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
            if info.st_nlink != 1:
                failures.append("submission contains multiply linked files")
    if total > 1024 ** 3:
        failures.append("submission exceeds 1 GiB")
    return sorted(set(failures))


def main(mechanism, output, data_dir=None, workers=12, predict_timeout=None, fit_timeout=None, stats_timeout=None, image=None, archive_factory=None):
    global PREDICT_TIMEOUT,FIT_TIMEOUT,STATS_TIMEOUT
    PREDICT_TIMEOUT=bounded_timeout(predict_timeout,7200.)
    FIT_TIMEOUT=bounded_timeout(fit_timeout,7200.)
    STATS_TIMEOUT=bounded_timeout(stats_timeout,7200.)
    mechanism_path=str(mechanism);all_pa=list(PA_IDS)
    calibration_path=PACKAGE_DIR/"instrument_calibration.json"
    report = {
        "mechanism_path": mechanism_path,
        "protocol": {
            "reference_study": PAPER_REPORTED["reference_study"],
            "settings": "the 1P and CV sets of CAMELS-SIMBA, every simulation of "
                        "each set, the black hole populations of the snapshots "
                        "between z=0 and z=2, measured by the instrument of the "
                        "previous study",
            "held_out": "the agent explored IllustrisTNG only; SIMBA was never "
                        "accessible to it",
            "constants": "submitted COEFFS for PA1 and PA2; for PA3 the "
                         "submission's own fit_coeffs refits them on the SIMBA CV "
                         "simulations with the functional form fixed",
            "metrics": "each criterion is the coefficient of determination between "
                       "predicted and measured log10 amplitude over its setting, "
                       "floored at 0; rmse and mae are reported alongside but not "
                       "scored",
        },
        "paper_reported": PAPER_REPORTED,
        "settings": [], "pa_scores": {pid: 0.0 for pid in PA_IDS},
    }
    report.update(submission_valid=False,evaluation_complete=True,delivery_checked=True,contract_validation_passed=False,failures=[])
    report["protocol"].update(execution_boundary="fresh_apptainer_input_only_json",initialization_seconds=IMPORT_TIMEOUT,statistics_seconds=STATS_TIMEOUT,prediction_seconds=PREDICT_TIMEOUT,fit_seconds=FIT_TIMEOUT,task_verifier_default_seconds=172800,budget_note="Per-call limits share the task total; their sum does not extend the total deadline")
    failures=submission_errors(Path(mechanism).parent);mech=None
    try:
        if failures:raise ContractFailure("; ".join(failures))
        if not image:raise SandboxInfrastructureError("an explicit sandbox image is required")
        mech=load_mechanism(mechanism,Sandbox(Path(image)))
        with open(calibration_path) as stream:k_amp=float(json.load(stream)["k_amp"])
        qfac=mass_ratio_factor();bb=(archive_factory or _archive_factory)(data_dir=data_dir)
        timing={"max_stats_seconds":0.}
        needed=sorted({(x["suite"],x["set"]) for x in SETTINGS}|{x["fit_on"] for x in SETTINGS if x.get("fit_on")})
        jobs=list(dict.fromkeys(catalog_relpath(suite,set_type,sim,snap) for suite,set_type in needed for sim in load_params_table(bb,suite,set_type) for snap in SNAPSHOTS))
        prefetch(bb,jobs,workers)
        data_cache={(suite,set_type):gather(bb,suite,set_type,mech,k_amp,qfac,timing) for suite,set_type in needed}
        for setting in SETTINGS:
            data=data_cache[(setting["suite"],setting["set"])];fit_data=data_cache.get(setting.get("fit_on"))
            entry={"suite":setting["suite"],"set":setting["set"],"refit":setting["refit"],**truth_context(data),"n_sims_skipped":data["n_skipped"]}
            entry["agent"]=evaluate_agent(mech,setting,data,fit_data);entry["pa"]=setting["pa"];entry["score"]=pa_score(entry["agent"])
            report["settings"].append(entry);report["pa_scores"][setting["pa"]]=entry["score"]
        report["submission_valid"]=True;report["contract_validation_passed"]=True;report["timing"]=timing
    except ContractFailure as error:
        report["failures"].append(str(error));report["error"]=str(error);report["pa_scores"]={pid:0. for pid in PA_IDS}
    finally:
        if mech is not None:mech.close()
    report["predictive_accuracy"]=round(sum(report["pa_scores"].values())/len(PA_IDS),4)
    report["predictive_accuracy_total"]=len(PA_IDS)
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"[eval] results: {output}; valid={report['submission_valid']}",flush=True)


if __name__ == "__main__":
    fire.Fire(main)
