import json
import os
import sys
import urllib.request

import fire

SERVER_URL = os.environ.get("BB_SERVER_URL", "http://127.0.0.1:9100")


def as_smiles(value):
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(str(v) for v in value) + "]"
    return str(value)


def call_server(method, **kwargs):
    payload = json.dumps({"method": method, "params": kwargs}).encode()
    req = urllib.request.Request(SERVER_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as resp:
        data = json.loads(resp.read())
    if not data.get("success"):
        print(json.dumps(data, indent=2, default=str))
        sys.exit(1)
    return data.get("result", data)


class CLI:
    def supported_elements(self):
        return call_server("supported_elements")

    def model_implemented_species(self):
        return call_server("model_implemented_species")

    def validate_smiles(self, smiles):
        return call_server("validate_smiles", smiles=as_smiles(smiles))

    def smiles_to_xyz(self, smiles, seed=42):
        return call_server("smiles_to_xyz", smiles=as_smiles(smiles), seed=seed)

    def load_xyz(self, xyz_file):
        return call_server("load_xyz", xyz_file=xyz_file)

    def single_point(self, xyz_file, charge=0, mult=1):
        return call_server("single_point", xyz_file=xyz_file, charge=charge, mult=mult)

    def optimize(self, xyz_file, fmax=0.05, max_steps=300, optimizer="BFGS", charge=0, mult=1):
        return call_server("optimize", xyz_file=xyz_file, fmax=fmax, max_steps=max_steps,
                           optimizer=optimizer, charge=charge, mult=mult)

    def neb(self, reactant_xyz, product_xyz, n_images=7, fmax=0.1, max_steps=100,
            climb=True, charge=0, mult=1):
        return call_server("neb", reactant_xyz=reactant_xyz, product_xyz=product_xyz,
                           n_images=n_images, fmax=fmax, max_steps=max_steps,
                           climb=climb, charge=charge, mult=mult)

    def vibrations(self, xyz_file, delta=0.01, imag_threshold=100.0, charge=0, mult=1):
        return call_server("vibrations", xyz_file=xyz_file, delta=delta,
                           imag_threshold=imag_threshold, charge=charge, mult=mult)

    def ts_optimize(self, ts_guess_xyz, charge=0, mult=1, coord_type="dlc",
                    max_cycles=300, hessian_recalc=10):
        return call_server("ts_optimize", ts_guess_xyz=ts_guess_xyz, charge=charge, mult=mult,
                           coord_type=coord_type, max_cycles=max_cycles, hessian_recalc=hessian_recalc)

    def irc(self, ts_xyz, charge=0, mult=1, max_cycles=100):
        return call_server("irc", ts_xyz=ts_xyz, charge=charge, mult=mult, max_cycles=max_cycles)

    def compare_structures(self, xyz_file_a, xyz_file_b):
        return call_server("compare_structures", xyz_file_a=xyz_file_a, xyz_file_b=xyz_file_b)

    def interpolate_structures(self, xyz_file_a, xyz_file_b, n_images=5):
        return call_server("interpolate_structures", xyz_file_a=xyz_file_a,
                           xyz_file_b=xyz_file_b, n_images=n_images)

    def get_energy_profile(self, xyz_files, charge=0, mult=1):
        return call_server("get_energy_profile", xyz_files=list(xyz_files),
                           charge=charge, mult=mult)


if __name__ == "__main__":
    fire.Fire(CLI, serialize=lambda x: json.dumps(x, indent=2, default=str))
