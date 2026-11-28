import json

PLACEHOLDER = "{uncatalyzed_mechanism}"
DATA_DIR = "/workspace/data"
MECHANISM_DIR = "/workspace/mechanism"
TS_NAME = "ts_uncatalyzed.xyz"


def xyz_lines(geom):
    rows = []
    for sym, xyz in zip(geom["symbols"], geom["coordinates"]):
        x, y, z = (float(v) for v in xyz)
        rows.append(f"{sym:<2s} {x:13.6f} {y:13.6f} {z:13.6f}")
    return "\n".join(rows)


def rate_determining_step(steps):
    def ts_energy(step):
        return (step.get("transition_state") or {}).get("energy_eV")

    if all(ts_energy(s) is not None for s in steps):
        return max(steps, key=ts_energy)

    def barrier(step):
        v = (step.get("activation_energy") or {}).get("value")
        return v if v is not None else float("-inf")

    return max(steps, key=barrier)


def render(instruction, handed):
    mech_file = handed / "mechanism" / "mechanism.json"
    mech = json.loads(mech_file.read_text())
    steps = mech.get("steps")
    if not (isinstance(steps, list) and steps):
        raise RuntimeError(f"{mech_file.name} has no non-empty 'steps' list")
    step = rate_determining_step(steps)
    ts, ea = step["transition_state"], step["activation_energy"]
    header = ("Uncatalyzed mechanism:" if len(steps) == 1 else
              f"Uncatalyzed mechanism with {len(steps)} elementary steps; shown here is the rate-determining step:")
    text = "\n".join([
        header,
        "",
        f"Transition state of {len(ts['symbols'])} atoms, saved as {DATA_DIR}/{TS_NAME}:",
        xyz_lines(ts),
        "",
        f"Activation energy without a catalyst: {ea['value']} {ea['unit']}",
        "",
        f"The previous chemist's full record is in {MECHANISM_DIR}/.",
    ])
    xyz = f"{len(ts['symbols'])}\nuncatalyzed transition state\n{xyz_lines(ts)}\n"
    return instruction.replace(PLACEHOLDER, text), {f"data/{TS_NAME}": xyz}
