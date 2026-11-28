import json
import hashlib
import math
from datetime import datetime, timezone
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from importlib.util import module_from_spec, spec_from_file_location

_judge_spec = spec_from_file_location("eureka_judge_helpers", Path(__file__).with_name("judge_service.py"))
_judge_helpers = module_from_spec(_judge_spec)
_judge_spec.loader.exec_module(_judge_helpers)
normalize_verdict = _judge_helpers.normalize_verdict
section_missing = _judge_helpers.section_missing
read_judgement = _judge_helpers.read_judgement

def verdict_problem(path, names, rubric):
    return _judge_helpers.verdict_problem(path, names, rubric, criteria_selector=judged_criteria)

import yaml
import string

TESTS = Path("/tests")
WORKSPACE = Path("/workspace")
LOGS = Path("/logs/verifier")
SCRATCH = Path("/tmp/eureka-verifier")
JUDGE_OUTPUT = "judgement.json"
DELIVERED = json.loads(os.environ.get("EUREKA_DELIVERABLES", "[]"))
JUDGE_SETTINGS = json.loads(os.environ.get("EUREKA_JUDGE", "{}"))
DELIVERABLES = [Path(d).name for d in DELIVERED]
CODE_FILE = next((d for d in DELIVERABLES if d.endswith(".py")), None)
HANDED = Path(DELIVERED[0]).parts[0] if DELIVERED else "mechanisms"
REQUIRED = JUDGE_SETTINGS.get("required", str(Path(*Path(DELIVERED[0]).parts[1:])) if DELIVERED else "")
HOST_EVALUATION = JUDGE_SETTINGS.get("evaluation") == "host"
OVERALL = "4_gated_overall"
NONE = "none"
PHASES = (("sc_tests", ("scientific_constraints",), False, True),
          ("si", ("insights",), True, bool(JUDGE_SETTINGS.get("code_in_insights", False))))
LEGACY_PHASES = {"sc_tests": "sc_c", "si": "insights_strict"}
SCORING_SECTIONS = ("predictive_accuracy", "scientific_constraints", "insights")
JUDGE_TIMEOUT_SEC = 7200
EVAL_PYTHON = os.environ.get("EUREKA_EVAL_PYTHON", "python3")
TIME_BUDGET = f"{JUDGE_TIMEOUT_SEC // 3600} hours"


def collapse(text):
    return " ".join(str(text).split())


def judged_criteria(section):
    return _judge_helpers.judged_criteria(section, include_machine_judges=True)


def criteria_block(section):
    criteria = judged_criteria(section) or section["criteria"]
    return "\n".join(f"- {c['id']}: {collapse(c['criterion'])}" for c in criteria)


def listed_criteria(section):
    if JUDGE_SETTINGS.get("list_all_criteria"):
        return "\n".join(f"  - {c['id']}: {collapse(c['criterion'])}" for c in section["criteria"])
    return criteria_block(section)


def clear(directory):
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def stage(files, kit, agent, with_simulator, with_code, named, root=None,
          data_file=None, submission_base=Path("submission")):
    root = WORKSPACE if root is None else root
    clear(root)
    for name in ("tmp/hf", "submission", "observations"):
        (root / name).mkdir(parents=True)
    submission = root / submission_base
    submission.mkdir(parents=True, exist_ok=True)
    shown = WORKSPACE / submission_base
    skip = () if with_code or CODE_FILE is None else (CODE_FILE,)
    fill, extras = {"time_budget": TIME_BUDGET}, []
    for delivered in DELIVERED:
        relative = Path(*Path(delivered).parts[1:])
        name = relative.name
        if name in skip:
            fill[name.replace(".", "_")] = NONE
            continue
        fill[name.replace(".", "_")] = str(shown / relative) if relative in files else NONE
        if relative in files and name in named:
            (submission / relative).parent.mkdir(parents=True, exist_ok=True)
            (submission / relative).write_bytes(files[relative])
    for rel in sorted(files):
        if (rel.name not in named and rel.name not in skip
                and "__pycache__" not in rel.parts and rel.suffix != ".pyc"):
            (submission / rel).parent.mkdir(parents=True, exist_ok=True)
            (submission / rel).write_bytes(files[rel])
            extras.append(f"{shown}/{rel}")
    fill["submission_extras"] = ", ".join(extras) or NONE
    listed = [(str(shown / p.relative_to(submission)), p.relative_to(submission))
              for p in sorted(submission.rglob("*")) if p.is_file()]
    if submission_base == Path("circuit"):
        def note(relative):
            if relative.as_posix() in ("mechanism.md", "influence_fn.py"):
                return "deliverable under mechanism/"
            if relative.as_posix() == "experiment.log":
                return "the agent's laboratory notebook, delivered under mechanism/"
            return "supporting file the agent left under mechanism/"
        fill["submission_files"] = "\n".join(f"  - `{path}`: {note(relative)}"
                                                  for path, relative in listed)
    else:
        fill["submission_files"] = "\n".join(path for path, _ in listed) or NONE
    fill["experiment_files"] = ("\n".join(f"  - `{path}`" for path, _ in listed)
                                or "  - (the chemist saved no files)")
    if data_file is not None:
        destination = root / "data" / "data.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data_file)
    if with_simulator:
        for name, text in kit.items():
            (root / name).write_text(text)
        if agent != "codex" and "AGENTS.md" in kit:
            (root / "CLAUDE.md").write_text(kit["AGENTS.md"])
    return fill


def stage_given(layout, handed, kit, agent, with_simulator, phase):
    clear(WORKSPACE)
    for name in layout.get("dirs", []):
        (WORKSPACE / name).mkdir(parents=True, exist_ok=True)
    phase_files = layout.get("phase_files", {})
    phase_fill = layout.get("phase_fill", {})
    legacy = LEGACY_PHASES.get(phase, phase)
    for rel, source in {**layout.get("files", {}), **phase_files.get(phase, phase_files.get(legacy, {}))}.items():
        (WORKSPACE / rel).parent.mkdir(parents=True, exist_ok=True)
        if "from" in source:
            (WORKSPACE / rel).write_bytes(handed[source["from"]])
        else:
            (WORKSPACE / rel).write_text(source["text"])
    if with_simulator:
        for name, text in kit.items():
            (WORKSPACE / name).write_text(text)
        if agent != "codex" and "AGENTS.md" in kit:
            (WORKSPACE / "CLAUDE.md").write_text(kit["AGENTS.md"])
    return {**layout.get("fill", {}), **phase_fill.get(phase, phase_fill.get(legacy, {}))}


def bridge(method, **params):
    body = json.dumps({"method": method, "params": {"key": os.environ["EUREKA_SIMULATOR_KEY"], **params}}).encode()
    request = urllib.request.Request(os.environ["EUREKA_SIMULATOR_URL"], data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7 * 24 * 3600) as response:
        reply = json.loads(response.read())
    if not reply.get("success"):
        raise SystemExit(f"the simulator's {method} failed: {reply.get('error')}")
    return reply["result"]


def host_inputs():
    inputs = {Path(a).parts[0]: f"{WORKSPACE}/{Path(a).parts[0]}"
              for a in json.loads(os.environ.get("EUREKA_ARTIFACTS", "[]")) if (WORKSPACE / a).exists()}
    if (WORKSPACE / "data" / "data.json").is_file():
        inputs["data"] = f"{WORKSPACE}/data/data.json"
    return inputs


def isolated_judge(index, phase, prompt):
    body = json.dumps({"key": os.environ["EUREKA_JUDGE_SERVICE_KEY"],
                       "index": index, "phase": phase, "prompt": prompt}).encode()
    request = urllib.request.Request(os.environ["EUREKA_JUDGE_SERVICE_URL"], data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7 * 24 * 3600) as response:
        reply = json.load(response)
    if not reply.get("success"):
        raise RuntimeError(f"independent judge phase failed: {reply.get('error')}")
    return reply["result"]


def dimension(per):
    points = sum(1.0 for v in per.values() if v is True)
    return {"points": points, "criteria": len(per), "passed_binary": int(points),
            "missing": sum(1 for v in per.values() if v not in (True, False)),
            "score": round(points / len(per), 4), "verdicts": per}


def score_judge(judgement, rubric, pa, machine):
    dimensions = {"predictive_accuracy": pa}
    for name in ("scientific_constraints", "insights"):
        if name not in rubric:
            continue
        section = rubric[name]
        returned = (judgement or {}).get(name)
        returned = returned if isinstance(returned, dict) else {}
        absent = set(section_missing(returned, judged_criteria(section)))
        decided = (machine or {}).get(name) or {}
        per = {}
        for c in section["criteria"]:
            if c.get("machine") and c.get("judge"):
                automatic = normalize_verdict(decided.get(c["id"]))
                reviewed = normalize_verdict(returned.get(c["id"]))
                v = (automatic and reviewed) if automatic is not None and reviewed is not None else None
            elif c.get("machine"):
                v = normalize_verdict(decided.get(c["id"]))
            else:
                v = None if c["id"] in absent else normalize_verdict(returned.get(c["id"]))
            per[c["id"]] = v if v in (True, False) else "missing"
        dimensions[name] = dimension(per)
    sc = dimensions["scientific_constraints"]
    ins = dimensions["insights"]
    gate_met = sc["passed_binary"] == sc["criteria"]
    scored = (pa["points"] + ins["points"]) / (pa["criteria"] + ins["criteria"])
    return {"dimensions": dimensions,
            "gated_overall": {"gate_met": gate_met, "scored": round(scored, 4),
                              "score": round(scored, 4) if gate_met else 0.0}}


def predictive_accuracy(report, criteria):
    scores = report.get("pa_scores") or {}
    per = {i: round(float(scores.get(i) or 0.0), 4) for i in [c["id"] for c in criteria] or list(scores)}
    points = round(sum(per.values()), 4)
    return {"points": points, "criteria": len(per), "passed_binary": sum(1 for v in per.values() if v >= 1.0),
            "missing": 0, "score": round(points / len(per), 4), "verdicts": per}


def mean(values):
    return round(sum(values) / len(values), 4)


def print_scores(per_judge, reward):
    print("=" * 78)
    for j in per_judge:
        print(f"  judge: {j['agent']} {j['model']}")
        for name, d in j["dimensions"].items():
            print(f"  {name:<24} {d['points']:7.3f} / {d['criteria']:<3d} = {d['score']:.4f}   "
                  f"(binary {d['passed_binary']}/{d['criteria']})" + (f"   missing: {d['missing']}" if d["missing"] else ""))
        g = j["gated_overall"]
        print(f"  {'GATED OVERALL':<24} {g['score']:7.4f}          PA+insights = {g['scored']:.4f}, "
              + ("All gates passed" if g["gate_met"] else "A required gate failed; score is zero"))
        print("-" * 78)
    print(f"  mean over {len(per_judge)} judge(s)")
    for key, value in reward.items():
        print(f"  {key.split('_', 1)[1]:<24} {value:7.4f}")
    print("=" * 78, flush=True)


PIPELINE_STAGES = ("mechanism_discovery", "scientific_constraints",
                   "predictive_evaluation", "scientific_insights")


class Pipeline:
    'Record verifier execution without confusing operational errors with scores.'

    def __init__(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.path = LOGS / "pipeline.json"
        self.current = None
        self.state = {
            "schema_version": 2, "status": "running", "stages": [
                {"name": name, "status": "pending"} for name in PIPELINE_STAGES],
            "events": [],
        }
        for name in ("reward.json", "reward.txt", "score.json", "evaluation_error.json"):
            (LOGS / name).unlink(missing_ok=True)
        self.record("verifier_started")

    def record(self, event, **details):
        self.state["events"].append({"event": event,
                                     "at": datetime.now(timezone.utc).isoformat(), **details})
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state, indent=2))
        temporary.replace(self.path)

    def start(self, name, **details):
        index = PIPELINE_STAGES.index(name)
        if any(stage["status"] != "completed" for stage in self.state["stages"][:index]):
            raise RuntimeError(f"Cannot start {name} before earlier stages complete")
        self.current = name
        self.state["stages"][index].update(status="running", **details)
        self.record("stage_started", stage=name)

    def complete(self, **details):
        self.state["stages"][PIPELINE_STAGES.index(self.current)].update(status="completed", **details)
        self.record("stage_completed", stage=self.current)
        self.current = None

    def stop(self, status, error):
        self.state.update(status=status, error=error)
        for stage in self.state["stages"]:
            if stage["status"] == "running":
                stage.update(status="failed", error=error)
            elif stage["status"] == "pending":
                stage.update(status="skipped", reason="An earlier stage did not complete")
        self.record("pipeline_stopped", status=status, stage=self.current, error=error)

    def finish(self):
        if any(stage["status"] != "completed" for stage in self.state["stages"]):
            raise RuntimeError("Cannot publish a complete pipeline with unfinished stages")
        self.state["status"] = "completed"
        self.record("pipeline_completed")


def validate_evaluation(results, criteria):
    if not isinstance(results, dict):
        raise RuntimeError("Evaluator report is not a JSON object")
    if results.get("pending_evaluations") or results.get("evaluation_complete") is False:
        pending = ", ".join(results.get("pending_evaluations") or ())
        raise RuntimeError("Predictive evaluation is incomplete" + (f": {pending}" if pending else ""))
    scores = results.get("pa_scores")
    if not isinstance(scores, dict):
        raise RuntimeError("Evaluator did not return predictive accuracy scores")
    for criterion in criteria:
        value = scores.get(criterion["id"])
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise RuntimeError(f"Evaluator did not return a valid score for {criterion['id']}")


def save_session(session, spec):
    out = LOGS / "judges" / f"{session['judge']}-{spec['agent']}-{spec['model'].split('/')[-1]}" / session["phase"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_prompt.txt").write_text(session["prompt"])
    (out / "transcript.log").write_text(session["transcript"])
    if session["judgement"] is not None:
        (out / JUDGE_OUTPUT).write_text(json.dumps(session["judgement"], indent=2))
    if session["notes"] is not None:
        (out / "judge_notes.md").write_text(session["notes"])


def main():
    pipeline = Pipeline()
    try:
        _main(pipeline)
    except (Exception, SystemExit) as exc:
        pipeline.stop("failed", f"{type(exc).__name__}: {exc}")
        for name in ("reward.json", "reward.txt"):
            (LOGS / name).unlink(missing_ok=True)
        error_path = LOGS / "evaluation_error.json"
        error = read_judgement(error_path) or {}
        error.update(evaluation_complete=False, stage=pipeline.current,
                     error=f"{type(exc).__name__}: {exc}")
        error_path.write_text(json.dumps(error, indent=2))
        (LOGS / "score.json").write_text(json.dumps({"status": "failed", **error}, indent=2))
        raise
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


def validate_judge_coverage(rubric, templates):
    for phase, wanted, *_ in PHASES:
        for name in wanted:
            if name in rubric and judged_criteria(rubric[name]) and f"{{{name}_criteria}}" not in templates[phase]:
                raise RuntimeError(f"Judge template {phase} omits required {name} criteria")


def judge_templates(tests):
    """Canonical phase names, with the original task filenames still supported."""
    templates = {}
    for phase, *_ in PHASES:
        path = tests / "judges" / f"{phase}.md"
        if not path.is_file():
            path = tests / "judges" / f"{LEGACY_PHASES[phase]}.md"
        templates[phase] = path.read_text()
        if "{completeness_criteria}" in templates[phase]:
            raise RuntimeError("Judge templates must assess only SC and SI; completeness is not a scoring dimension")
    return templates


def run_judge_phase(pipeline, index, spec, phase, rubric, templates, fill, sessions,
                    *, missing_context=False):
    wanted, with_simulator, _ = next((wanted, simulator, code)
                                    for name, wanted, simulator, code in PHASES if name == phase)
    names = tuple(name for name in wanted if name in rubric
                  and f"{{{name}_criteria}}" in templates[phase])
    pipeline.record("judge_phase_started", judge=index, agent=spec["agent"],
                    model=spec["model"], phase=phase)
    stage_number = 2 if phase == "sc_tests" else 4
    print(f"[verify] stage {stage_number}: judge {index + 1} {spec['agent']} {spec['model']}, "
          f"phase {phase}", flush=True)
    if with_simulator and JUDGE_SETTINGS.get("judge_kit", True) and JUDGE_SETTINGS.get("reset_simulator"):
        bridge("reset")
    fill = dict(fill)
    if missing_context:
        known = {"output_dir", "tmp_dir", "judge_output", *fill,
                 *(f"{name}_criteria" for name in names)}
        missing = {field for _, field, _, _ in string.Formatter().parse(templates[phase])
                   if field and field not in known}
        fill.update({field: NONE for field in missing})
        if missing:
            pipeline.record("invalid_submission_context_unavailable", phase=phase, fields=sorted(missing))
    prompt = templates[phase].format(output_dir=str(WORKSPACE), tmp_dir=str(WORKSPACE / "tmp"),
                                     judge_output=JUDGE_OUTPUT, **fill,
                                     **{f"{name}_criteria": listed_criteria(rubric[name]) for name in names})
    try:
        result = isolated_judge(index, phase, prompt)
    except Exception as exc:
        (LOGS / "evaluation_error.json").write_text(json.dumps({
            "evaluation_complete": False, "judge": spec["model"], "phase": phase,
            "error": str(exc)}, indent=2))
        raise
    verdict_path = LOGS / f"judge-{phase}-{index}-verdict.json"
    try:
        if result.get("judgement") is not None:
            verdict_path.write_text(json.dumps(result["judgement"]))
        if result.get("judgement") is None or verdict_problem(verdict_path, names, rubric):
            (LOGS / "judge_failure.log").write_text(result.get("transcript", ""))
            (LOGS / "evaluation_error.json").write_text(json.dumps({
                "evaluation_complete": False, "judge": spec["model"], "phase": phase,
                "submission_modified": result.get("submission_modified", False),
                "error": "Judge did not produce a complete valid verdict within its budget"}, indent=2))
            raise RuntimeError("Incomplete or invalid judge result; no scientific reward published")
    finally:
        verdict_path.unlink(missing_ok=True)
    blocks = {name: result["judgement"][name] for name in names
              if isinstance(result["judgement"].get(name), dict)}
    session = {"judge": index, "phase": phase, "prompt": prompt, **result}
    sessions.append(session)
    save_session(session, spec)
    pipeline.record("judge_phase_completed", judge=index, phase=phase)
    return blocks


def _main(pipeline):
    pipeline.start("mechanism_discovery", source="Harbor artifact handoff")
    judges = json.loads(os.environ["EUREKA_JUDGES"])
    if not judges:
        raise RuntimeError("At least one judge is required for the complete pipeline")
    rubric = yaml.safe_load((TESTS / "rubric.yaml").read_text())
    rubric = {name: rubric[name] for name in SCORING_SECTIONS}
    templates = judge_templates(TESTS)
    validate_judge_coverage(rubric, templates)
    kit = {p.name: p.read_text() for p in WORKSPACE.iterdir() if p.is_file() and p.name != "eval_results.json"}
    kit.pop("CLAUDE.md", None)
    handed = WORKSPACE / HANDED
    files = ({p.relative_to(handed): p.read_bytes() for p in handed.rglob("*") if p.is_file()}
             if handed.is_dir() else {})
    earlier = WORKSPACE / "eval_results.json"
    report = earlier.read_bytes() if earlier.is_file() else None
    rejudged = report is not None
    nothing = REQUIRED and Path(REQUIRED) not in files
    handed_over = ({str(p.relative_to(WORKSPACE)): p.read_bytes() for p in sorted(WORKSPACE.rglob("*"))
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
                   if HOST_EVALUATION else {})
    data_path = WORKSPACE / "data" / "data.json"
    sc_data = (data_path.read_bytes() if "influence_fn.py" in DELIVERABLES and data_path.is_file()
               else None)
    if nothing:
        # Missing/invalid submissions are scientific rejections. They do not
        # prevent the independent reviewers from assessing the available record.
        report = json.dumps({"submission_valid": False, "evaluation_complete": False,
                             "failures": [f"{HANDED}/{REQUIRED} was not handed in"],
                             "pa_scores": {}}).encode()
        rejudged = False
    pipeline.complete(artifact_count=len(files), required_present=not bool(nothing),
                      artifacts={str(rel): hashlib.sha256(data).hexdigest() for rel, data in files.items()})
    sessions = []
    judgements = [{} for _ in judges]
    pipeline.start("scientific_constraints", judge_count=len(judges))
    sc_root = LOGS / "sc-stage"
    try:
        sc_root.mkdir(mode=0o700)
        phase, wanted, with_simulator, with_code = PHASES[0]
        if phase != "sc_tests":
            raise RuntimeError("SC must be the first judge phase")
        named = {name for name in DELIVERABLES
                 if f"{{{name.replace('.', '_')}}}" in templates[phase]}
        sc_base = Path("circuit") if "influence_fn.py" in DELIVERABLES else Path("submission")
        sc_fill = stage(files, kit, judges[0]["agent"], with_simulator, with_code,
                        named, root=sc_root, data_file=sc_data, submission_base=sc_base)
        for index, spec in enumerate(judges):
            judgements[index].update(run_judge_phase(
                pipeline, index, spec, phase, rubric, templates, sc_fill, sessions,
                missing_context=bool(nothing)))
        pipeline.complete(completed_phases=len(judges))
    finally:
        shutil.rmtree(sc_root, ignore_errors=True)
    pipeline.start("predictive_evaluation", source="submission_contract" if nothing else
                   "rejudge" if rejudged else "evaluator")
    if HOST_EVALUATION and not rejudged and not nothing:
        print("[verify] stage 3: the evaluation, on this node through the verifier's simulator", flush=True)
        report = json.dumps(bridge("evaluate", inputs=host_inputs())).encode()
    clear(WORKSPACE)
    LOGS.mkdir(parents=True, exist_ok=True)

    evaluation_log = ""
    if nothing:
        print("[verify] stage 3: required submission missing; predictive reward is gated to zero", flush=True)
    elif rejudged:
        print("[verify] stage 3: the evaluation of the rejudged trial is reused", flush=True)
    elif not HOST_EVALUATION:
        print("[verify] stage 3: the held-out test set", flush=True)
        shutil.rmtree(SCRATCH, ignore_errors=True)
        for rel, data in files.items():
            (SCRATCH / "mechanisms" / rel).parent.mkdir(parents=True, exist_ok=True)
            (SCRATCH / "mechanisms" / rel).write_bytes(data)
        evaluation = subprocess.run([EVAL_PYTHON, str(TESTS / "evaluate.py"), "--mechanism",
                                     str(SCRATCH / "mechanisms" / CODE_FILE),
                                     "--output", str(SCRATCH / "eval_results.json")], capture_output=True, text=True)
        evaluation_log = evaluation.stdout + evaluation.stderr
        (LOGS / "evaluation.log").write_text(evaluation_log)
        if evaluation.returncode != 0:
            print(evaluation_log, flush=True)
            raise SystemExit("the evaluation failed")
        report = (SCRATCH / "eval_results.json").read_bytes()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    clear(TESTS)
    results = json.loads(report)
    (LOGS / "eval_results.json").write_bytes(report)
    if not isinstance(results, dict):
        raise RuntimeError("Evaluator report is not a JSON object")
    submission_valid = results.get("submission_valid") is not False
    if results.get("pending_evaluations") or results.get("status") == "failed":
        raise RuntimeError("Predictive evaluation is incomplete: pending work or an operational failure")
    if submission_valid:
        validate_evaluation(results, rubric["predictive_accuracy"]["criteria"])
    # Never use partial/high PA values from a rejected submission. Preserve its
    # original report, and label these zeros as a gate rather than measurements.
    pa = predictive_accuracy(results if submission_valid else {"pa_scores": {}},
                             rubric["predictive_accuracy"]["criteria"])
    pipeline.state["submission_valid"] = submission_valid
    pipeline.complete(pa_criteria=[c["id"] for c in rubric["predictive_accuracy"]["criteria"]],
                      outcome="scored" if submission_valid else "invalid_submission",
                      submission_valid=submission_valid, predictive_scores_measured=submission_valid,
                      failures=results.get("failures", []))
    pipeline.start("scientific_insights", judge_count=len(judges))
    for failure in results.get("failures", []):
        print(f"[verify] the evaluation could not score: {failure}", flush=True)
    with_kit = JUDGE_SETTINGS.get("judge_kit", True)
    phase, wanted, with_simulator, with_code = PHASES[1]
    if phase != "si":
        raise RuntimeError("SI must be the second judge phase")
    for index, spec in enumerate(judges):
        if "judge_stage" in results:
            fill = stage_given(results["judge_stage"], handed_over, kit, spec["agent"],
                               with_simulator and with_kit, phase)
        else:
            named = {name for name in DELIVERABLES
                     if f"{{{name.replace('.', '_')}}}" in templates[phase]}
            fill = stage(files, kit, spec["agent"], with_simulator, with_code, named)
        judgements[index].update(run_judge_phase(
            pipeline, index, spec, phase, rubric, templates, fill, sessions,
            missing_context=not submission_valid))
    for index, spec in enumerate(judges):
        spec["score"] = score_judge(judgements[index], rubric, pa, results.get("machine_verdicts"))
        if not submission_valid:
            spec["score"]["gated_overall"].update(gate_met=False, score=0.0,
                                               execution_contract_passed=False)
        spec["judgement"] = judgements[index]
    pipeline.complete(completed_phases=len(judges))
    clear(WORKSPACE)
    print(evaluation_log, end="", flush=True)
    (LOGS / "eval_results.json").write_bytes(report)

    rounds = {f"{s['judge']}-{s['phase']}": {"rounds": s["rounds"], "seconds": s["seconds"]} for s in sessions}
    per_judge = [{"agent": s["agent"], "model": s["model"], "judgement": s["judgement"], **s["score"]}
                 for s in judges]
    reward = {
        "1_scientific_constraints": mean([j["dimensions"]["scientific_constraints"]["score"] for j in per_judge]),
        "2_predictive_accuracy": pa["score"],
        "3_insights": mean([j["dimensions"]["insights"]["score"] for j in per_judge]),
        OVERALL: mean([j["gated_overall"]["score"] for j in per_judge]),
    }
    if not submission_valid:
        reward[OVERALL] = 0.0
    failures = {"evaluation_failures": results["failures"]} if "failures" in results else {}
    (LOGS / "score.json").write_text(json.dumps({"status": "completed", "evaluation_complete": True,
                                                 "submission_valid": submission_valid,
                                                 "predictive_scores_measured": submission_valid,
                                                 "pipeline": "pipeline.json", "reward": reward,
                                                 "judges": per_judge, "sessions": rounds,
                                                 **failures}, indent=2))
    (LOGS / "reward.json").write_text(json.dumps(reward))
    print_scores(per_judge, reward)
    pipeline.finish()


if __name__ == "__main__":
    main()
