import hashlib
import json
import errno
import math
import os
import stat
from pathlib import Path
import sys

_SIMULATOR_SOURCE = Path(os.environ["EUREKA_SIMULATOR_SOURCE"]) if os.environ.get("EUREKA_SIMULATOR_SOURCE") else Path(__file__).resolve().parents[2] / "simulator"
sys.path.insert(0, str(_SIMULATOR_SOURCE))
from secure_io import read_json

import fire
import numpy as np
from PIL import Image

PROBLEM = "reaction_discovery"
TESTS = Path(__file__).resolve().parent
DATA = TESTS / "data"
PA_IDS = ("PA1", "PA2", "PA3", "PA4", "PA5", "PA6")
ACTIVATION_ENERGY_TOLERANCE_KCAL_MOL = 3.0
REACTION_ENERGY_TOLERANCE_KCAL_MOL = 3.0
TS_RMSD_TOLERANCE_A = 0.25
EV_TO_KCAL = 23.060547830619026
CONTAINER_WORKSPACE = "/workspace"
CONTAINER_SUBMISSION = f"{CONTAINER_WORKSPACE}/submission"
REFERENCE_FILE = "reference.json"


def collapse(text):
    return " ".join(str(text).split())


def as_arrays(geom):
    symbols = [str(s) for s in geom["symbols"]]
    coords = np.asarray(geom["coordinates"], dtype=float).reshape(-1, 3)
    return symbols, coords


def heavy_rmsd(geom_a, geom_b):
    sa, xa = as_arrays(geom_a)
    sb, xb = as_arrays(geom_b)
    if len(sa) != len(sb) or sa != sb:
        return None
    keep = [i for i, s in enumerate(sa) if s != "H"]
    if len(keep) < 3:
        keep = list(range(len(sa)))
    p = xa[keep] - xa[keep].mean(axis=0)
    q = xb[keep] - xb[keep].mean(axis=0)
    h = p.T @ q
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    p_rot = p @ rot.T
    return float(np.sqrt(((p_rot - q) ** 2).sum(axis=1).mean()))


def reference_steps(instance):
    gt = instance["ground_truth"]
    info = instance["input_info"]
    if isinstance(gt.get("steps"), list) and gt["steps"]:
        return [{"ts": s["transition_state"], "ea": float(s["activation_energy"]["value"]),
                 "ea_type": s["activation_energy"].get("type", ""),
                 "reactant": [s["reactant"]] if s.get("reactant") else info["reactants"],
                 "product": [s["product"]] if s.get("product") else info["products"]}
                for s in gt["steps"]]
    return [{"ts": gt["transition_state"], "ea": float(gt["activation_energy"]["value"]),
             "ea_type": gt["activation_energy"].get("type", ""),
             "reactant": info["reactants"], "product": info["products"]}]


def reference_reaction_energy(instance):
    de = instance["ground_truth"].get("reaction_energy")
    if not isinstance(de, dict) or de.get("value") is None:
        return None
    return {"value": float(de["value"]), "unit": de.get("unit", "kcal/mol"), "type": de.get("type", "")}


def evaluate_step(index, ref, agent_step):
    out = {"step": index + 1, "ref_ea": ref["ea"], "rmsd": None, "ea": None, "ea_ok": False}
    if not isinstance(agent_step, dict):
        out["note"] = "the agent reported no step here"
        return out
    ts = agent_step.get("transition_state") or {}
    if ts.get("coordinates"):
        out["rmsd"] = heavy_rmsd(ts, ref["ts"])
    ea = (agent_step.get("activation_energy") or {}).get("value")
    out["ea"] = float(ea) if ea is not None else None
    out["ea_ok"] = out["ea"] is not None and abs(out["ea"] - ref["ea"]) <= ACTIVATION_ENERGY_TOLERANCE_KCAL_MOL
    return out


def clip(value):
    value=float(value)
    if not math.isfinite(value): raise ValueError('non-finite prediction')
    return max(0.0, min(1.0, value))


def scored(value, reason):
    return {"score": round(clip(value), 4), "reason": collapse(reason)}


def machine_verdicts(mechanism_dir, instance):
    refs = reference_steps(instance)
    ref_de = reference_reaction_energy(instance)
    ids = [cid for cid in PA_IDS if cid != "PA5" or len(refs) > 1]
    mech = read_json(Path(mechanism_dir) / 'mechanism.json')
    validate_mechanism(mech)

    out = {}
    agent_steps = mech.get("steps") if isinstance(mech.get("steps"), list) else []
    per = [evaluate_step(i, ref, agent_steps[i] if i < len(agent_steps) else None) for i, ref in enumerate(refs)]

    rmsds = [p["rmsd"] for p in per]
    geometry = [0.0 if r is None else clip(1.0 - r / (2 * TS_RMSD_TOLERANCE_A)) for r in rmsds]
    out["PA1"] = scored(
        sum(geometry) / len(geometry),
        f"heavy-atom RMSD to the reference TS per step: {[None if r is None else round(r, 3) for r in rmsds]} A; "
        f"score per step = 1 - RMSD / {2 * TS_RMSD_TOLERANCE_A} A clipped to [0, 1], averaged over "
        f"{len(refs)} reference step(s) ({len(agent_steps)} reported)")

    energies = [0.0 if p["ea"] is None else clip(1.0 - abs(p["ea"] - p["ref_ea"]) / (2 * ACTIVATION_ENERGY_TOLERANCE_KCAL_MOL))
                for p in per]
    ea_text = ", ".join(f"step {p['step']}: reported {p['ea']} vs reference {p['ref_ea']:.2f}" for p in per)
    out["PA2"] = scored(
        sum(energies) / len(energies),
        f"activation energy in kcal/mol, {ea_text}; score per step = 1 - |error| / "
        f"{2 * ACTIVATION_ENERGY_TOLERANCE_KCAL_MOL} clipped to [0, 1], averaged over the steps; "
        f"reference type: {refs[0]['ea_type'] or 'unspecified'}")

    r_es = [g.get("energy_eV") for g in mech.get("reactants", [])]
    p_es = [g.get("energy_eV") for g in mech.get("products", [])]
    if ref_de is None:
        missing = "the reference carries no reaction energy"
        out["PA3"] = scored(0.0, missing)
        out["PA6"] = scored(0.0, missing)
    elif r_es and p_es and None not in r_es and None not in p_es:
        agent_de = (sum(float(e) for e in p_es) - sum(float(e) for e in r_es)) * EV_TO_KCAL
        out["PA3"] = scored(
            1.0 - abs(agent_de - ref_de["value"]) / (2 * REACTION_ENERGY_TOLERANCE_KCAL_MOL),
            f"reaction energy from the reported energies {agent_de:.2f} vs reference {ref_de['value']:.2f} kcal/mol "
            f"({ref_de['type'] or 'unspecified'}); score = 1 - |error| / {2 * REACTION_ENERGY_TOLERANCE_KCAL_MOL} "
            f"clipped to [0, 1]")
        out["PA6"] = scored(
            1.0 if (agent_de >= 0) == (ref_de["value"] >= 0) else 0.0,
            f"reported reaction energy {agent_de:.2f} vs reference {ref_de['value']:.2f} kcal/mol; "
            f"the mechanism calls the reaction {'unfavourable' if agent_de >= 0 else 'favourable'}, "
            f"the reference {'unfavourable' if ref_de['value'] >= 0 else 'favourable'}")
    else:
        missing = "reactant or product energies missing from mechanism.json"
        out["PA3"] = scored(0.0, missing)
        out["PA6"] = scored(0.0, missing)

    out["PA4"] = scored(
        1.0 - abs(len(agent_steps) - len(refs)) / len(refs),
        f"{len(agent_steps)} step(s) reported against {len(refs)} in the reference; "
        f"score = 1 - |difference| / {len(refs)} clipped to [0, 1]")

    eas = [p["ea"] for p in per]
    ref_eas = [r["ea"] for r in refs]
    if len(refs) > 1:
        if any(e is None for e in eas):
            out["PA5"] = scored(
                0.0, "a reported step has no activation energy, so no rate-limiting step follows from it")
        else:
            got, want = int(np.argmax(eas)), int(np.argmax(ref_eas))
            value = ref_eas[got] / ref_eas[want] if ref_eas[want] > 0 else float(got == want)
            out["PA5"] = scored(
                value, f"highest reported barrier is step {got + 1}, whose reference barrier is "
                       f"{ref_eas[got]:.2f} kcal/mol; the reference's highest is step {want + 1} at "
                       f"{ref_eas[want]:.2f}; score = {ref_eas[got]:.2f} / {ref_eas[want]:.2f}")
    return {cid: out[cid] for cid in ids}


def listed(root, handed, prefix=""):
    files, lines = {}, []
    if root and Path(root).is_dir():
        for p in sorted(Path(root).rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(root).as_posix()
            shown = f"{prefix}/{rel}" if prefix else rel
            files[f"submission/{shown}"] = {"from": f"{handed}/{rel}"}
            lines.append(f"  - `{CONTAINER_SUBMISSION}/{shown}`")
    return files, lines


def judge_stage(mechanism, catalysis, reference, best_catalyst):
    mechanism_files, mechanism_lines = listed(mechanism, "mechanism")
    catalyst_root = Path(catalysis) / "catalyst" if catalysis else None
    catalyst_files, catalyst_lines = listed(catalyst_root, "catalysis/catalyst", "catalyst")
    chosen = f"  - `{CONTAINER_SUBMISSION}/catalyst/catalyst.json`"
    none = "  - (the chemist saved no files)"
    return {
        "dirs": ["tmp", "observations"],
        "files": mechanism_files,
        "phase_files": {"si": {**catalyst_files,
                                            REFERENCE_FILE: {"text": json.dumps(reference, indent=2)}}},
        "phase_fill": {
            "sc_tests": {"experiment_files": "\n".join(mechanism_lines) or none},
            "si": {
                "experiment_files": "\n".join(mechanism_lines + catalyst_lines) or none,
                "catalyst_file": chosen if chosen in catalyst_lines
                else "  - (catalyst/catalyst.json was never produced)",
                "gt_catalyst": best_catalyst,
                "reference_file": f"{CONTAINER_WORKSPACE}/{REFERENCE_FILE}",
            },
        },
    }


def validate_mechanism(mech):
    if not isinstance(mech,dict): raise ValueError('mechanism must be a JSON object')
    def finite(value):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('expected finite numeric value')
    def geometry(item,energy=False):
        if not isinstance(item,dict):raise ValueError('invalid geometry')
        symbols=item.get('symbols');coords=item.get('coordinates')
        if not isinstance(symbols,list) or not symbols or len(symbols)>4096 or any(s not in ('H','C','N','O') for s in symbols):
            raise ValueError('invalid element list')
        if not isinstance(coords,list) or len(coords)!=len(symbols):raise ValueError('coordinate count mismatch')
        for row in coords:
            if not isinstance(row,list) or len(row)!=3:raise ValueError('expected XYZ coordinates')
            for v in row:finite(v)
        if energy:finite(item.get('energy_eV'))
    for name in ('reactants','products'):
        group=mech.get(name)
        if not isinstance(group,list) or not group:raise ValueError('missing '+name)
        for item in group:geometry(item,True)
    steps=mech.get('steps')
    if not isinstance(steps,list) or not steps or len(steps)>4096:raise ValueError('missing or oversized steps')
    for step in steps:
        if not isinstance(step,dict):raise ValueError('invalid step')
        geometry(step.get('transition_state'),True)
        ea=step.get('activation_energy')
        if not isinstance(ea,dict) or ea.get('unit')!='kcal/mol':raise ValueError('activation energy unit must be kcal/mol')
        finite(ea.get('value'))


def main(output_dir, mechanism=None, catalysis=None, submission_error=None):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    result=out/'results.json';result.unlink(missing_ok=True)
    manifest=read_json(DATA/'manifest.json')
    for name,digest in manifest['files'].items():
        path=DATA/name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('reaction reference integrity failure: '+name)
    instance=read_json(DATA/'instance.json');reference=read_json(DATA/REFERENCE_FILE)
    best_catalyst=read_json(DATA/'catalyst.json')['best_catalyst']
    if instance['id']!=manifest['instance_id'] or reference['id']!=instance['id']:
        raise RuntimeError('reaction reference instance mismatch')
    problems=[];valid=True
    try:
        if submission_error:raise ValueError(submission_error)
        if mechanism is None:raise ValueError('mechanism directory missing')
        for name in ('mechanism.json','mechanism.md','reaction_coordinate.png','experiment.log'):
            path=Path(mechanism)/name
            info=path.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or not info.st_size:
                raise ValueError('missing or unsafe deliverable: '+name)
        with Image.open(Path(mechanism)/'reaction_coordinate.png') as image:
            if image.format!='PNG':raise ValueError('reaction_coordinate.png is not PNG')
            image.verify()
        machine=machine_verdicts(mechanism,instance)
    except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError,OSError,Image.DecompressionBombError,np.linalg.LinAlgError) as exc:
        if isinstance(exc,OSError) and exc.errno not in (None,errno.ENOENT,errno.ELOOP,errno.ENOTDIR,errno.EACCES):raise
        valid=False;problems=[f'invalid scientific submission: {type(exc).__name__}: {exc}']
        ids=[cid for cid in PA_IDS if cid!='PA5' or len(reference_steps(instance))>1]
        machine={cid:scored(0,problems[0]) for cid in ids}
    report={'problem':PROBLEM,'instance':instance['id'],'submission_valid':valid,'evaluation_complete':True,
            'pa_scores':{cid:v['score'] for cid,v in machine.items()},
            'pa_reasons':{cid:v['reason'] for cid,v in machine.items()},'problems':problems,
            'judge_stage':judge_stage(mechanism,catalysis,reference,best_catalyst)}
    report['predictive_accuracy']=round(sum(report['pa_scores'].values())/len(report['pa_scores']),4)
    temporary=out/'results.json.part';temporary.write_text(json.dumps(report,indent=2,allow_nan=False));os.replace(temporary,result)


if __name__=='__main__':fire.Fire(main)
