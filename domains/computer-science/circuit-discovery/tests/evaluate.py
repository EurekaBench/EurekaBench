import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import fire

BLACKBOX = "llama3"
TASK = "mcqa"
SPLIT = "test"
EVAL_HEAD = 100
NUM_EXAMPLES = 100
BATCH_SIZE = 1
STEERING = dict(n_test=1000, n_off_task=100, n_tokens=10)
TESTS = Path(__file__).resolve().parent
CONTAINER_SUBMISSION = "/workspace/submission"
NONE = "none"
SUBMISSION_FILES = {"importances_json": "circuit/importances.json",
                    "method_py": "method/method.py",
                    "experiments_md": "experiments.md"}
GENERALIZATION = ("gemma2/mcqa", "gemma2/arc-easy", "llama3/arc-challenge")
MIB_SOTA = {"llama3/mcqa": {"CMD": 0.09, "CPR": 1.87}, "gemma2/mcqa": {"CMD": 0.06, "CPR": 1.71},
            "gemma2/arc-easy": {"CMD": 0.04, "CPR": 1.70}, "llama3/arc-challenge": {"CMD": 0.18, "CPR": 0.98}}
STEER_SUCCESS_MIN = 0.75
STEER_KL_MAX = 0.50
NONE_REASON = ("get_scores does not take the arguments run_attribution.py passes (method.py contract); "
               "recorded as None, which scores 0")

sys.path.insert(0, str(TESTS))
from src.mi.circuit.method_sandbox import copy_submission_tree
from src.mi.circuit.analysis import REFERENCE_METHOD, pa_details


def norm_cmd(cmd, sota):
    return sota / (sota + max(float(cmd), 0.0))


def norm_cpr(cpr, sota):
    return float(cpr) / (float(cpr) + sota) if float(cpr) > 0 else 0.0


def read_metric(eval_dir, inst, metric, split="test"):
    bb, task = inst.split("/")
    absolute = "True" if metric == "CMD" else "False"
    hits = sorted(Path(eval_dir).glob(f"*/{task}_{bb}_{split}_abs-{absolute}.json"))
    if not hits:
        return None
    with open(hits[0]) as f:
        return json.load(f).get(metric)


def predictive_accuracy_verdicts(run_dir, inst, split="test"):
    sota = MIB_SOTA
    root = Path(run_dir) / "eval" / "method"
    plan = [("Direct", root / "direct", inst), ("Rerun", root / "rerun", inst)]
    plan += [("Generalization", root / "generalization", g) for g in GENERALIZATION]
    out = {}
    for label, eval_dir, target in plan:
        for metric in ("CMD", "CPR"):
            cid = f"PA-{label}-{target}-{metric}"
            raw = read_metric(eval_dir, target, metric, split) if eval_dir.is_dir() else None
            s = sota[target][metric]
            if raw is None:
                out[cid] = {"verdict": 0.0,
                            "reason": f"no {metric} for {target} under {label.lower()}; the circuit was not produced, which scores 0"}
                continue
            v = norm_cmd(raw, s) if metric == "CMD" else norm_cpr(raw, s)
            out[cid] = {"verdict": round(v, 4),
                        "reason": f"{label} on {target}: {metric}={raw:.4f} against the MIB best {s}"}
    return out


def steering_verdicts(run_dir):
    hits = sorted(Path(run_dir).glob("steering_*/eval/eval_results.json"))
    if not hits:
        return {"I7": {"verdict": False,
                       "reason": "no steering eval results under this run"}}
    expected = {"steer_to_first_option", "steer_to_last_option", "steer_to_symbol"}
    if {json.loads(p.read_text()).get("steering_target") for p in hits} != expected or len(hits) != 3:
        return {"I7": {"verdict": False, "reason": "all three declared steering targets must be evaluated"}}
    succ, kls, names = [], [], []
    for h in hits:
        with open(h) as f:
            d = json.load(f)
        succ.append(float(d["steering_success_rate"]))
        kls.append(float(d["kl_minimality_avg"]))
        names.append(d.get("steering_target", h.parts[-3]))
    m_succ = sum(succ) / len(succ)
    m_kl = sum(kls) / len(kls)
    ok = bool(m_succ >= STEER_SUCCESS_MIN and m_kl <= STEER_KL_MAX)
    return {"I7": {"verdict": ok,
                   "reason": (f"over {len(hits)} targets ({', '.join(names)}): mean "
                              f"steering_success_rate {m_succ:.3f} against the {STEER_SUCCESS_MIN} bar, "
                              f"mean kl_minimality_avg {m_kl:.3f} against the {STEER_KL_MAX} bar")}}


def judge_stage(mech):
    named = {rel for rel in SUBMISSION_FILES.values()}
    files, fill, extras = {}, {}, []
    if mech.is_dir():
        for p in sorted(mech.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(mech)
            files[f"submission/{rel}"] = {"from": f"mechanisms/{rel}"}
            if str(rel) not in named:
                extras.append(f"{CONTAINER_SUBMISSION}/{rel}")
    for key, rel in SUBMISSION_FILES.items():
        fill[key] = f"{CONTAINER_SUBMISSION}/{rel}" if (mech / rel).is_file() else NONE
    fill["submission_extras"] = ", ".join(extras) or NONE
    return {"dirs": ["tmp"], "files": files, "fill": fill,
            "phase_files": {"si": {"data/data.json": {"from": "data/data.json"}}}}


class Evaluation:
    def __init__(self, env):
        self.env = env
        self.failures = []
        self.submission_failures = []

    def module(self, module, *args, failure):
        command = [sys.executable, "-m", module, *[str(a) for a in args]]
        print("[eval] $", " ".join(command), flush=True)
        code = subprocess.run(command, cwd=TESTS, env=self.env,
                              timeout=max(7200, int(os.environ.get("EUREKA_CIRCUIT_EVAL_TIMEOUT_SEC", "7200")))).returncode
        if code == 3:
            self.submission_failures.append(failure)
        elif code:
            print(f"[FAIL] {failure}", flush=True)
            self.failures.append(failure)

    def eval_circuit(self, circuit_file, bb, tk, out_dir, lvl, abl, mname="method"):
        for absolute in (False, True):
            done = Path(out_dir) / f"{mname}_{abl}_{lvl}" / f"{tk}_{bb}_{SPLIT}_abs-{absolute}.json"
            if done.is_file():
                print(f"[skip] {bb}/{tk} {'--absolute' if absolute else '--cpr'} already scored: {done}")
                continue
            print(f"[eval_circuit] {bb}/{tk} {'--absolute' if absolute else '--cpr'} <- {circuit_file}", flush=True)
            self.module("src.mi.circuit.eval.run_evaluation", "--models", bb, "--tasks", tk, "--method", mname,
                        "--ablation", abl, "--level", lvl, "--split", SPLIT, "--batch-size", BATCH_SIZE,
                        "--head", EVAL_HEAD, "--circuit-files", circuit_file, "--output-dir", out_dir,
                        *(["--absolute"] if absolute else []), failure=f"eval {bb}/{tk} {'--absolute' if absolute else ''}")

    @staticmethod
    def scored(out_dir, bb, tk, lvl, abl, mname="method"):
        d = Path(out_dir) / f"{mname}_{abl}_{lvl}"
        return (d / f"{tk}_{bb}_{SPLIT}_abs-False.json").is_file() and (d / f"{tk}_{bb}_{SPLIT}_abs-True.json").is_file()

    @staticmethod
    def record_none(out_dir, bb, tk, lvl, abl, reason):
        d = Path(out_dir) / f"method_{abl}_{lvl}"
        d.mkdir(parents=True, exist_ok=True)
        for absolute, metric in ((False, "CPR"), (True, "CMD")):
            f = d / f"{tk}_{bb}_{SPLIT}_abs-{absolute}.json"
            if not f.exists():
                f.write_text(json.dumps({metric: None, "note": reason}) + "\n")
        print(f"[none] {bb}/{tk}: {reason}")

    def attribute_circuit(self, method_file, bb, tk, circuit_dir):
        if (Path(circuit_dir) / f"model={bb}_task={tk}" / "importances.json").is_file():
            return
        self.module("src.mi.circuit.eval.run_attribution", "--models", bb, "--tasks", tk, "--method-file",
                    method_file, "--split", "train", "--num-examples", NUM_EXAMPLES, "--batch-size", BATCH_SIZE,
                    "--circuit-dir", circuit_dir, failure=f"attribution {bb}/{tk}")

    def regenerate(self, method_file, bb, tk, out_dir, lvl, abl, contract_ok, label):
        if self.scored(out_dir, bb, tk, lvl, abl):
            print(f"[skip] {bb}/{tk} {label} already scored")
        elif not contract_ok:
            self.record_none(out_dir, bb, tk, lvl, abl, NONE_REASON)
        else:
            self.attribute_circuit(method_file, bb, tk, out_dir)
            circuit = Path(out_dir) / f"model={bb}_task={tk}" / "importances.json"
            if circuit.is_file():
                self.eval_circuit(circuit, bb, tk, out_dir, lvl, abl)
            else:
                print(f"[warn] {label} produced no circuit at {circuit}")


def read_method_const(name, file, default):
    if not file.is_file():
        return default
    choices = {"LEVEL": {"edge", "node", "neuron"},
               "ABLATION": {"patching", "counterfactual", "zero", "mean", "mean-positional", "optimal"}}
    nodes = [node.value for node in ast.parse(file.read_text()).body
             if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    if len(nodes) != 1:
        raise ValueError(f"{name} must be one literal string")
    value = ast.literal_eval(nodes[0])
    if not isinstance(value, str) or value not in choices[name]:
        raise ValueError(f"invalid {name}")
    return value


def main(output_dir, mechanisms=None, steering=None, data=None):
    out = Path(output_dir)
    run = out / "run"
    run.mkdir(parents=True)
    if mechanisms:
        copy_submission_tree(mechanisms, run / "mechanisms")
    inst = f"{BLACKBOX}/{TASK}"
    env = dict(os.environ, PYTHONPATH=str(TESTS),
               PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    evaluation = Evaluation(env)

    mech_dir = run / "mechanisms"
    method_file = mech_dir / "method" / "method.py"
    direct_circuit = mech_dir / "circuit" / "importances.json"
    eval_root = run / "eval" / "method"
    missing = [name for name in SUBMISSION_FILES.values() if not (mech_dir / name).is_file()]
    contract_ok = not missing
    contract_error = "missing deliverables" if missing else ""
    try:
        level = read_method_const("LEVEL", method_file, "edge")
        ablation = read_method_const("ABLATION", method_file, "patching")
        if ablation == "counterfactual":
            ablation = "patching"
    except (ValueError, SyntaxError) as exc:
        level, ablation, contract_ok, contract_error = "edge", "patching", False, str(exc)
    print(f"level={level}, ablation={ablation}, split={SPLIT}, batch_size={BATCH_SIZE}, "
          f"num_examples={NUM_EXAMPLES}", flush=True)

    if contract_ok and direct_circuit.is_file():
        print(f"--- 1/4 direct ({inst}) ---", flush=True)
        evaluation.eval_circuit(direct_circuit, BLACKBOX, TASK, eval_root / "direct", level, ablation)
    else:
        print(f"[warn] no {direct_circuit}; skipping direct")
    if method_file.is_file():
        print(f"--- 2/4 rerun ({inst}) ---", flush=True)
        evaluation.regenerate(method_file, BLACKBOX, TASK, eval_root / "rerun", level, ablation, contract_ok,
                              "rerun")
        for pair in GENERALIZATION:
            gen_bb, gen_task = pair.split("/")
            print(f"--- 3/4 generalization ({pair}) ---", flush=True)
            evaluation.regenerate(method_file, gen_bb, gen_task, eval_root / "generalization", level, ablation,
                                  contract_ok, f"generalization {pair}")
    else:
        print(f"[warn] no {method_file}; skipping rerun and generalization")
    for target in sorted(p for p in Path(steering).iterdir() if p.is_dir() and p.name in {"steer_to_first_option", "steer_to_last_option", "steer_to_symbol"}) if steering else []:
        steer_dir = run / f"steering_steer={target.name}"
        copy_submission_tree(target, steer_dir / "mechanisms")
        (steer_dir / "configs.json").write_text(json.dumps({"task": TASK, "steering_target": target.name,
                                                            "blackbox": BLACKBOX}, indent=2))
        print(f"--- 4/4 steering ({steer_dir.name}) ---", flush=True)
        if any(not (steer_dir / "mechanisms" / name).is_file() for name in ("selected_components.json", "steering_values.pt", "steering_results.json")):
            continue
        evaluation.module("src.mi.circuit.eval.run_steering", f"--output_dir={steer_dir}",
                          f"--n_test={STEERING['n_test']}", f"--n_off_task={STEERING['n_off_task']}",
                          f"--n_tokens={STEERING['n_tokens']}", f"--out_file={steer_dir / 'eval' / 'eval_results.json'}",
                          failure=f"steering eval {steer_dir.name}")

    pa = predictive_accuracy_verdicts(run, inst, SPLIT)
    try:
        details = pa_details(run, inst, GENERALIZATION, MIB_SOTA, TESTS / "data" / "MIB_reference")
        reference = (f"{sum(1 for d in details.values() if d['reached_reference'])}/{len(details)} "
                     f"at or above the reference")
    except Exception as exc:
        reference = f"no human reference to compare with ({exc})"
    steering_results = steering_verdicts(run)
    report = {
        "instance": inst,
        "pa_scores": {cid: v["verdict"] for cid, v in pa.items()},
        "pa_reasons": {cid: v["reason"] for cid, v in pa.items()},
        "reference": {"method": REFERENCE_METHOD, "predictive_accuracy": reference},
        "steering": steering_results,
        "machine_verdicts": {"insights": steering_results},
        "evaluation": {str(p.relative_to(run)): json.loads(p.read_text())
                       for p in sorted(run.rglob("*.json"))
                       if re.search(r"_abs-(True|False)\.json$", p.name) or p.name == "eval_results.json"},
        "judge_stage": judge_stage(mech_dir),
        "failures": evaluation.failures,
        "status": "failed" if evaluation.failures else "complete",
        "submission_valid": contract_ok and not evaluation.submission_failures and not list(run.rglob("contract_failure.json")),
        "submission_failures": evaluation.submission_failures,
        "missing_deliverables": missing,
        "contract_error": contract_error,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"pa_scores": report["pa_scores"], "steering": report["steering"],
                      "failures": evaluation.failures}, indent=2), flush=True)


if __name__ == "__main__":
    fire.Fire(main)
