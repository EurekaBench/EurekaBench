import json
import os
import stat
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import fire

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssa_residue
from equation_program import EquationContractError
from equation_sandbox import _read_regular

PROBLEM = "ice_shelf_flow_laws"
SHELF = "Amery"
SEED = 2134
LW = "0.1,1"
N_PT = "7000,6500,7000,600"
EPOCH1 = 2000000
EPOCH2 = 100000
DATA_DIR = HERE / "data"
PA_IDS = ("PA1", "PA2", "PA3", "PA4", "PA5")
RESIDUE_KEYS = {"PA1": "rel_err_f1", "PA2": "rel_err_f2"}
DATA_FIELDS = {"PA3": ("u", "u_g"), "PA4": ("v", "v_g"), "PA5": ("h2", "h_g")}


def clip(x):
    return max(0.0, min(1.0, x))


def finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def relative_l2(pred, obs):
    import numpy as np
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    if pred.shape != obs.shape:
        raise EquationContractError("prediction and observation shapes differ")
    ok = np.isfinite(obs)
    if not ok.any():
        raise RuntimeError("no finite observed values")
    if not np.isfinite(pred[ok]).all():
        raise EquationContractError("prediction is non-finite at observed points")
    denominator=float(np.linalg.norm(obs[ok]))
    error=float(np.linalg.norm(pred[ok]-obs[ok]))
    return error/denominator if denominator else (0.0 if error==0 else float("inf"))


def pa_measurements(report):
    from scipy.io import loadmat
    summary_path = Path(report["residue_summary"])
    with open(summary_path) as f:
        whole = json.load(f)["summary"]["zones"]["whole_shelf"]
    fields = loadmat(str(summary_path.parent / "fields.mat"))
    out = {cid: float(whole[key]["mean"]) for cid, key in RESIDUE_KEYS.items()}
    for cid, (pred, obs) in DATA_FIELDS.items():
        out[cid] = relative_l2(fields[pred], fields[obs])
    return out


def pa_scores(measured):
    return {cid: (round(clip(1.0 - float(measured[cid])), 4)
                  if finite(measured.get(cid)) else None)
            for cid in PA_IDS}


def evaluation_root(output, verifier_logs=Path("/logs/verifier")):
    # Harbor's verifier log mount is persistent and absent from judge inputs.
    # A direct CLI invocation keeps diagnostics beside its explicitly named report.
    return verifier_logs / "ssa_eval" if verifier_logs.is_dir() else Path(output).resolve().parent / "ssa_eval"


def main(mechanism, output, seed=SEED, epoch1=EPOCH1, epoch2=EPOCH2):
    started = time.time()
    mechanisms = Path(mechanism).resolve().parent
    out_dir = evaluation_root(output)
    submission = out_dir / "submission"
    submission.mkdir(parents=True, exist_ok=True)
    missing = [name for name in ("equations.py", "interface.json", "experiment.log") if not (mechanisms/name).is_file()]
    staging_error = None
    try:
        for name in ("equations.py", "interface.json"):
            if (mechanisms/name).is_file():
                (submission/name).write_bytes(_read_regular(mechanisms/name,1024*1024))
    except (OSError,ValueError) as exc:
        staging_error=str(exc)
    operational_error = None
    contract_error = None
    try:
        if missing or staging_error:
            raise EquationContractError(staging_error or "missing deliverables: " + ", ".join(missing))
        status = ssa_residue.main(["--mode", "agent", "--run-dir", str(submission), "--shelf", SHELF,
                                   "--seed", str(seed), "--stage", "all", "--tag", "", "--data-dir", str(DATA_DIR),
                                   "--out-dir", str(out_dir), "--float64", "--lw", LW, "--n-pt", N_PT,
                                   "--epoch1", str(epoch1), "--epoch2", str(epoch2)])
    except EquationContractError as exc:
        contract_error = str(exc)
        status = contract_error
    except (Exception, SystemExit) as exc:
        traceback.print_exc()
        operational_error = f"{type(exc).__name__}: {exc}"
        status = operational_error
    verdict_path = out_dir / f"eval_results_{SHELF}.json"
    verdict = (json.loads(verdict_path.read_text()) if verdict_path.is_file()
               else {"score": 0, "gate_failures": [f"the inversion ended with status {status} and wrote no verdict"]})
    if not verdict_path.is_file() and not contract_error and not operational_error:
        operational_error = "inversion produced no verdict"
    report = {"status": "failed" if operational_error else "complete",
              "submission_valid": not missing and not contract_error and verdict.get("score") == 1,
              "missing_deliverables": missing, "operational_error": operational_error,
              "problem": PROBLEM, "seed": seed, "shelf": SHELF, "verdict": verdict,
              "problems": list(verdict.get("gate_failures") or []),
              "pa_scores": {pid: 0.0 for pid in PA_IDS}}
    if verdict.get("score") == 1:
        try:
            measured = pa_measurements(verdict)
            report["measured"] = measured
            report["pa_scores"] = {pid: (v if v is not None else 0.0) for pid,v in pa_scores(measured).items()}
        except EquationContractError as exc:
            report["submission_valid"] = False
            report["problems"].append(str(exc))
    report["predictive_accuracy"] = round(sum(report["pa_scores"].values()) / len(PA_IDS), 4)
    report["wall_clock_seconds"] = round(time.time() - started, 1)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(report, f, indent=2, default=str)
    for problem in report["problems"]:
        print(f"[eval] {problem}")
    print(f"[eval] predictive accuracy: {json.dumps(report['pa_scores'])} -> {report['predictive_accuracy']}")


if __name__ == "__main__":
    fire.Fire(main)
