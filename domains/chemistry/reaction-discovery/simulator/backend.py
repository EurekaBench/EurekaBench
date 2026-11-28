import contextlib
import io
import logging
import os
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.calculators.calculator import Calculator, all_changes
from ase.data import chemical_symbols
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS, LBFGS
from ase.vibrations import Vibrations
from rdkit import Chem
from rdkit.Chem import AllChem

def gpu_policy(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("reaction discovery requires an allocated CUDA GPU")
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    names = [device.name for device in devices]

    def capable(device, minimum_gib):
        return device.major >= 8 and device.total_memory >= minimum_gib * 1024**3

    if len(devices) == 1 and capable(devices[0], 70):
        return {"device": "cuda:0", "devices": ["cuda:0"], "names": names}
    if len(devices) == 2 and all(capable(device, 42) for device in devices):
        return {"device": "cuda:0", "devices": ["cuda:0", "cuda:1"], "names": names}
    raise RuntimeError(
        "reaction discovery requires one GPU with at least 70 GiB or two with "
        f"at least 42 GiB each and compute capability 8.0 or newer; received {names}"
    )


HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903

SUPPORTED_Z = (1, 6, 7, 8)
SUPPORTED_SYMBOLS = ("H", "C", "N", "O")


class AIMNet2xModel:
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        if hasattr(self.model, "impemented_species"):
            self.implemented_species = self.model.impemented_species.cpu().numpy()
        else:
            self.implemented_species = np.asarray(SUPPORTED_Z)

    def compute(self, numbers, coord_ang, charge=0, want_forces=False, want_hessian=False):
        numbers_t = torch.as_tensor(numbers, dtype=torch.long, device=self.device).reshape(1, -1)
        coord_t = torch.as_tensor(coord_ang, dtype=torch.float, device=self.device).reshape(1, -1, 3)
        charge_t = torch.as_tensor([float(charge)], dtype=torch.float, device=self.device)
        if want_forces:
            coord_t.requires_grad_(True)
        with torch.jit.optimized_execution(False):
            out = self.model({"coord": coord_t, "numbers": numbers_t, "charge": charge_t})
        energy = out["energy"]
        result = {
            "energy_eV": float(energy.item()),
            "charges": out["charges"].detach().cpu().numpy().reshape(-1),
        }
        if want_forces:
            grad, = torch.autograd.grad(energy.sum(), coord_t)
            result["forces_eV_per_A"] = (-grad).detach().cpu().numpy().reshape(-1, 3)
        if want_hessian:
            result["hessian_eV_per_A2"] = self.numerical_hessian(numbers, coord_ang, charge)
        return result

    def numerical_hessian(self, numbers, coord_ang, charge, delta=1e-3):
        pos = np.asarray(coord_ang, dtype=np.float64).reshape(-1, 3).copy()
        n = pos.shape[0] * 3
        hess = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            atom_i, dim_i = divmod(i, 3)
            pos_p = pos.copy(); pos_p[atom_i, dim_i] += delta
            pos_m = pos.copy(); pos_m[atom_i, dim_i] -= delta
            f_p = self.compute(numbers, pos_p, charge, want_forces=True)["forces_eV_per_A"].flatten()
            f_m = self.compute(numbers, pos_m, charge, want_forces=True)["forces_eV_per_A"].flatten()
            hess[i, :] = -(f_p - f_m) / (2.0 * delta)
        return 0.5 * (hess + hess.T)


class AIMNet2xCalculator(Calculator):
    implemented_properties = ["energy", "forces", "charges"]

    def __init__(self, model, charge=0, mult=1, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.charge = charge
        self.mult = mult

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        want_forces = "forces" in properties
        res = self.model.compute(self.atoms.numbers, self.atoms.get_positions(),
                                 charge=self.charge, want_forces=want_forces)
        self.results["energy"] = res["energy_eV"]
        self.results["charges"] = res["charges"]
        if want_forces:
            self.results["forces"] = res["forces_eV_per_A"]


@contextlib.contextmanager
def silenced():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def clean_pysis_file_handlers():
    for name in ("pysis", "pysis.internal_coords", "pysis.opt", "pysis.afir",
                 "pysis.wavefunction", "pysis.instanton", "pysis.diabatization",
                 "internal_coords", "irc", "cos", "dimer", "tsoptimizer",
                 "calculator", "dynamics", "stocastic"):
        logger = logging.getLogger(name)
        logger.handlers = [h for h in logger.handlers if not isinstance(h, logging.FileHandler)]


def make_pysis_calc(model, charge, mult):
    with silenced():
        from pysisyphus.calculators.Calculator import Calculator as PysisCalc
        from pysisyphus.constants import AU2EV, ANG2BOHR
        from pysisyphus.elem_data import ATOMIC_NUMBERS
    ev_to_au = 1.0 / AU2EV

    class AIMNet2xPysisCalc(PysisCalc):
        implemented_properties = ["energy", "forces", "hessian"]

        def __init__(self, **kwargs):
            super().__init__(charge=charge, mult=mult, **kwargs)
            self.model = model

        def prepare(self, atoms, coords):
            nums = [ATOMIC_NUMBERS[a.lower()] for a in atoms]
            coord_ang = np.asarray(coords).reshape(-1, 3) / ANG2BOHR
            return nums, coord_ang

        def get_energy(self, atoms, coords):
            nums, coord_ang = self.prepare(atoms, coords)
            r = self.model.compute(nums, coord_ang, charge=self.charge, want_forces=False)
            return {"energy": r["energy_eV"] * ev_to_au}

        def get_forces(self, atoms, coords):
            nums, coord_ang = self.prepare(atoms, coords)
            r = self.model.compute(nums, coord_ang, charge=self.charge, want_forces=True)
            forces_au = r["forces_eV_per_A"].flatten() * (ev_to_au / ANG2BOHR)
            return {"energy": r["energy_eV"] * ev_to_au, "forces": forces_au.astype(np.float64)}

        def get_hessian(self, atoms, coords):
            nums, coord_ang = self.prepare(atoms, coords)
            r = self.model.compute(nums, coord_ang, charge=self.charge, want_forces=True, want_hessian=True)
            forces_au = r["forces_eV_per_A"].flatten() * (ev_to_au / ANG2BOHR)
            hess_au = r["hessian_eV_per_A2"] * (ev_to_au / (ANG2BOHR ** 2))
            return {"energy": r["energy_eV"] * ev_to_au,
                    "forces": forces_au.astype(np.float64),
                    "hessian": hess_au.astype(np.float64)}

    return AIMNet2xPysisCalc()


def smiles_to_atoms(smiles, seed=42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    positions = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())])
    return Atoms(symbols=symbols, positions=positions)


class AIMNet2xBlackbox:
    MODEL_NAME = "aimnet2_rxn"

    def __init__(self, output_dir="./observations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.file_counter = 0

    def get_model(self):
        if self.model is None:
            path = os.environ.get("AIMNET2_MODEL_PATH")
            if not path:
                raise RuntimeError("AIMNET2_MODEL_PATH names the potential file; the launcher sets it")
            gpu_policy(torch)
            self.model = AIMNet2xModel(path,device='cuda:0')
        return self.model

    def new_ase_calc(self, charge=0, mult=1):
        return AIMNet2xCalculator(self.get_model(), charge=charge, mult=mult)

    def new_pysis_calc(self, charge=0, mult=1):
        return make_pysis_calc(self.get_model(), charge, mult)

    def next_file(self, prefix, ext="xyz"):
        self.file_counter += 1
        return str(self.output_dir / f"{prefix}_{self.file_counter:04d}.{ext}")

    def supported_elements(self):
        return {"model": self.MODEL_NAME, "atomic_numbers": list(SUPPORTED_Z),
                "symbols": list(SUPPORTED_SYMBOLS)}

    def model_implemented_species(self):
        zs = self.get_model().implemented_species.tolist()
        return {"atomic_numbers": zs, "symbols": [chemical_symbols[z] for z in zs]}

    def validate_smiles(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"valid": False, "reason": "RDKit could not parse SMILES"}
        mol_h = Chem.AddHs(mol)
        unsupported = sorted({a.GetSymbol() for a in mol_h.GetAtoms() if a.GetAtomicNum() not in SUPPORTED_Z})
        if unsupported:
            return {"valid": False, "reason": f"unsupported elements: {unsupported}"}
        if any(a.GetNumRadicalElectrons() for a in mol_h.GetAtoms()):
            return {"valid": False, "reason": "open-shell (radical electrons present)"}
        return {"valid": True}

    def smiles_to_xyz(self, smiles, seed=42):
        check = self.validate_smiles(smiles)
        if not check["valid"]:
            return {"error": check["reason"], "smiles": smiles}
        atoms = smiles_to_atoms(smiles, seed=seed)
        if atoms is None:
            return {"error": f"failed to embed 3D coordinates for: {smiles}"}
        path = self.next_file("mol", "xyz")
        write(path, atoms)
        return {"xyz_file": path, "num_atoms": len(atoms), "symbols": atoms.get_chemical_symbols()}

    def load_xyz(self, xyz_file):
        atoms = read(xyz_file)
        return {"num_atoms": len(atoms), "symbols": atoms.get_chemical_symbols(),
                "positions": atoms.get_positions().tolist()}

    def single_point(self, xyz_file, charge=0, mult=1):
        atoms = read(xyz_file)
        atoms.calc = self.new_ase_calc(charge=charge, mult=mult)
        energy = float(np.asarray(atoms.get_potential_energy()).item())
        forces = atoms.get_forces()
        return {"energy_eV": energy, "forces_eV_per_A": forces.tolist(),
                "max_force_eV_per_A": float(np.max(np.abs(forces))), "xyz_file": xyz_file}

    def optimize(self, xyz_file, fmax=0.05, max_steps=300, optimizer="BFGS", charge=0, mult=1):
        atoms = read(xyz_file)
        atoms.calc = self.new_ase_calc(charge=charge, mult=mult)
        out_path = self.next_file("opt", "xyz")
        log_path = self.next_file("opt", "log")
        opt_cls = LBFGS if optimizer == "LBFGS" else BFGS
        opt = opt_cls(atoms, logfile=log_path)
        converged = opt.run(fmax=fmax, steps=max_steps)
        write(out_path, atoms)
        return {"optimized_xyz": out_path,
                "energy_eV": float(np.asarray(atoms.get_potential_energy()).item()),
                "max_force_eV_per_A": float(np.max(np.abs(atoms.get_forces()))),
                "converged": bool(converged), "steps": opt.nsteps}

    def neb(self, reactant_xyz, product_xyz, n_images=7, fmax=0.1, max_steps=100,
            climb=True, charge=0, mult=1):
        initial = read(reactant_xyz); initial.calc = self.new_ase_calc(charge=charge, mult=mult)
        final = read(product_xyz); final.calc = self.new_ase_calc(charge=charge, mult=mult)
        images = [initial]
        while len(images) < n_images + 1:
            img = initial.copy(); img.calc = self.new_ase_calc(charge=charge, mult=mult)
            images.append(img)
        images.append(final)
        band = NEB(images, climb=climb, parallel=False, method="improvedtangent")
        band.interpolate("idpp")
        log_path = self.next_file("neb", "log")
        opt = BFGS(band, logfile=log_path)
        converged = opt.run(fmax=fmax, steps=max_steps)
        energies = [float(np.asarray(img.get_potential_energy()).item()) for img in images]
        ts_idx = int(np.argmax(energies))
        ts_path = self.next_file("ts_guess", "xyz")
        write(ts_path, images[ts_idx])
        image_paths = []
        for i, img in enumerate(images):
            p = self.next_file(f"neb_image_{i:02d}", "xyz")
            write(p, img); image_paths.append(p)
        return {"forward_barrier_eV": float(energies[ts_idx] - energies[0]),
                "reverse_barrier_eV": float(energies[ts_idx] - energies[-1]),
                "ts_guess_xyz": ts_path, "ts_image_index": ts_idx,
                "energies_eV": energies, "image_xyz_files": image_paths,
                "converged": bool(converged), "steps": opt.nsteps}

    def vibrations(self, xyz_file, delta=0.01, imag_threshold=100.0, charge=0, mult=1):
        atoms = read(xyz_file)
        atoms.calc = self.new_ase_calc(charge=charge, mult=mult)
        vib_dir = self.next_file("vib", "dir")
        os.makedirs(vib_dir, exist_ok=True)
        vib = Vibrations(atoms, name=os.path.join(vib_dir, "vib"), delta=delta)
        vib.run()
        real_freqs, imag_freqs = [], []
        for f in vib.get_frequencies():
            if abs(f.imag) > imag_threshold:
                imag_freqs.append(float(f.imag))
            elif f.real > imag_threshold:
                real_freqs.append(float(f.real))
        zpe = float(vib.get_zero_point_energy())
        vib.clean()
        return {"frequencies_cm-1": real_freqs, "imaginary_frequencies_cm-1": imag_freqs,
                "n_imaginary": len(imag_freqs), "zpe_eV": zpe,
                "is_minimum": len(imag_freqs) == 0,
                "is_transition_state": len(imag_freqs) == 1}

    def ts_optimize(self, ts_guess_xyz, charge=0, mult=1, coord_type="dlc",
                    max_cycles=300, hessian_recalc=10):
        with silenced():
            from pysisyphus.helpers import geom_from_xyz_file
            from pysisyphus.tsoptimizers.RSIRFOptimizer import RSIRFOptimizer
        clean_pysis_file_handlers()
        ts_guess_xyz = str(Path(ts_guess_xyz).resolve())
        out_dir = self.next_file("tsopt", "dir")
        os.makedirs(out_dir, exist_ok=True)
        prev_dir = os.getcwd()
        os.chdir(out_dir)
        try:
            with silenced():
                geom = geom_from_xyz_file(ts_guess_xyz, coord_type=coord_type)
                clean_pysis_file_handlers()
                geom.set_calculator(self.new_pysis_calc(charge=charge, mult=mult))
                opt = RSIRFOptimizer(geom, thresh="gau", hessian_init="calc",
                                     hessian_recalc=hessian_recalc, max_cycles=max_cycles,
                                     trust_max=0.3, trust_min=0.01, dump=True)
                opt.run()
        finally:
            os.chdir(prev_dir)
        ts_path = self.next_file("ts_opt", "xyz")
        symbols = [s.capitalize() for s in geom.atoms]
        write(ts_path, Atoms(symbols=symbols, positions=geom.coords3d * BOHR_TO_ANG))
        return {"ts_xyz": ts_path, "energy_eV": float(geom.energy * HARTREE_TO_EV),
                "converged": bool(opt.is_converged), "steps": opt.cur_cycle}

    def irc(self, ts_xyz, charge=0, mult=1, max_cycles=100):
        with silenced():
            from pysisyphus.helpers import geom_from_xyz_file
            from pysisyphus.irc.EulerPC import EulerPC
        clean_pysis_file_handlers()
        ts_xyz = str(Path(ts_xyz).resolve())
        out_dir = self.next_file("irc", "dir")
        os.makedirs(out_dir, exist_ok=True)
        prev_dir = os.getcwd()
        os.chdir(out_dir)
        try:
            with silenced():
                geom = geom_from_xyz_file(ts_xyz, coord_type="cart")
                clean_pysis_file_handlers()
                geom.set_calculator(self.new_pysis_calc(charge=charge, mult=mult))
                irc_obj = EulerPC(geom, max_cycles=max_cycles, hessian_init="calc",
                                  rms_grad_thresh=0.0005)
                irc_obj.run()
        finally:
            os.chdir(prev_dir)
        energies_ev = [e * HARTREE_TO_EV for e in irc_obj.all_energies]
        symbols = [s.capitalize() for s in geom.atoms]
        image_paths = []
        for i, coords in enumerate(irc_obj.all_coords):
            pos = np.array(coords).reshape(-1, 3) * BOHR_TO_ANG
            p = self.next_file(f"irc_image_{i:02d}", "xyz")
            write(p, Atoms(symbols=symbols, positions=pos)); image_paths.append(p)
        return {"forward_endpoint_xyz": image_paths[0] if image_paths else None,
                "backward_endpoint_xyz": image_paths[-1] if image_paths else None,
                "energies_eV": energies_ev, "image_xyz_files": image_paths,
                "n_images": len(image_paths)}

    def compare_structures(self, xyz_file_a, xyz_file_b):
        a = read(xyz_file_a); b = read(xyz_file_b)
        if len(a) != len(b):
            return {"rmsd_A": None, "same_composition": False,
                    "error": f"different atom counts: {len(a)} vs {len(b)}"}
        b_copy = b.copy()
        minimize_rotation_and_translation(a, b_copy)
        diff = a.get_positions() - b_copy.get_positions()
        rmsd = float(np.sqrt((diff ** 2).sum(axis=1).mean()))
        return {"rmsd_A": rmsd,
                "same_composition": a.get_chemical_symbols() == b.get_chemical_symbols()}

    def interpolate_structures(self, xyz_file_a, xyz_file_b, n_images=5):
        a = read(xyz_file_a); b = read(xyz_file_b)
        if len(a) != len(b):
            return {"error": f"different atom counts: {len(a)} vs {len(b)}"}
        paths = []
        for i in range(n_images + 2):
            t = i / (n_images + 1)
            interp = a.copy()
            interp.set_positions((1 - t) * a.get_positions() + t * b.get_positions())
            p = self.next_file(f"interp_{i:02d}", "xyz")
            write(p, interp); paths.append(p)
        return {"image_xyz_files": paths, "n_total": len(paths)}

    def get_energy_profile(self, xyz_files, charge=0, mult=1):
        energies = []
        for f in xyz_files:
            atoms = read(f); atoms.calc = self.new_ase_calc(charge=charge, mult=mult)
            energies.append(float(np.asarray(atoms.get_potential_energy()).item()))
        ref = energies[0] if energies else 0.0
        return {"energies_eV": energies, "relative_energies_eV": [e - ref for e in energies]}
