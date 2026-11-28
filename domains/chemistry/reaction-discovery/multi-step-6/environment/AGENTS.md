# AIMNet2-rxn chemistry blackbox

You have access to a blackbox that wraps the AIMNet2-rxn machine-learned potential.
Every command is invoked through a CLI and returns JSON on stdout. The CLI talks
to a long-running server that keeps the potential in memory; the server is already
running, so you neither start nor stop it. Energies are in eV, forces in eV per
Angstrom. The potential uses its own energy zero, so absolute energies are not
total electronic energies; only energy differences (barriers, reaction energies)
are meaningful.

## Constraints

| Constraint | Allowed |
|---|---|
| Elements | H, C, N, O |
| Net charge | any integer; the species is evaluated closed-shell at that charge |
| Multiplicity | closed-shell only (no open-shell radicals) |

Call `validate_smiles` before passing a structure to an energy command; any SMILES
with an element outside the set above is out of scope.

## Commands

```bash
python /workspace/bb_cli.py <command> [--arg=value ...]
```

| Command | Arguments | Purpose |
|---|---|---|
| `supported_elements` | (none) | Static element and charge scope. |
| `model_implemented_species` | (none) | Elements the loaded model actually supports (read from the model file at runtime). |
| `validate_smiles` | `--smiles` | Check a SMILES is in the element scope and closed-shell. |
| `smiles_to_xyz` | `--smiles` [`--seed=42`] | Embed a 3D conformer (RDKit ETKDGv3 + MMFF), write it to disk, return the `xyz_file`. |
| `load_xyz` | `--xyz_file` | Return element symbols and Cartesian positions of a saved geometry. |
| `single_point` | `--xyz_file` [`--charge=0` `--mult=1`] | Potential energy, atomic forces, and the maximum force at one geometry. |
| `optimize` | `--xyz_file` [`--fmax=0.05` `--max_steps=300` `--optimizer=BFGS` `--charge=0` `--mult=1`] | Relax to a local minimum (BFGS/LBFGS). Returns the optimized xyz and its energy. |
| `neb` | `--reactant_xyz` `--product_xyz` [`--n_images=7` `--fmax=0.1` `--max_steps=100` `--climb=True` `--charge=0` `--mult=1`] | Climbing-image NEB between two optimized endpoints. Returns the band energies, the highest-image transition-state guess xyz, and every image xyz. |
| `vibrations` | `--xyz_file` [`--delta=0.01` `--imag_threshold=100.0` `--charge=0` `--mult=1`] | Normal-mode frequencies. Returns real and imaginary frequencies, ZPE, and the flags `is_minimum` / `is_transition_state`. |
| `ts_optimize` | `--ts_guess_xyz` [`--charge=0` `--mult=1` `--coord_type=dlc` `--max_cycles=300` `--hessian_recalc=10`] | Saddle-point refinement (pysisyphus RS-IRFO). Hessians come from central differences of the analytical forces. Returns the refined TS xyz and its energy. |
| `irc` | `--ts_xyz` [`--charge=0` `--mult=1` `--max_cycles=100`] | Intrinsic reaction coordinate from a refined TS (pysisyphus EulerPC). Returns forward/backward endpoint xyz and per-image energies. |
| `compare_structures` | `--xyz_file_a` `--xyz_file_b` | RMSD after rotation/translation alignment. |
| `interpolate_structures` | `--xyz_file_a` `--xyz_file_b` [`--n_images=5`] | Linear interpolation between two geometries. |
| `get_energy_profile` | `--xyz_files=[p1,p2,...]` [`--charge=0` `--mult=1`] | Single-point energies along a list of geometries, absolute and relative to the first. |

## Typical reaction workflow (reactant + product to transition state and barrier)

```bash
# 1. Optimize the reactant(s) and product to local minima.
python /workspace/bb_cli.py optimize --xyz_file=/path/to/reactant.xyz
python /workspace/bb_cli.py optimize --xyz_file=/path/to/product.xyz

# 2. Climbing-image NEB between the two optimized endpoints -> transition-state guess.
python /workspace/bb_cli.py neb \
    --reactant_xyz=/path/to/opt_R.xyz \
    --product_xyz=/path/to/opt_P.xyz \
    --n_images=7 --climb=True

# 3. Refine the guess to a true saddle point.
python /workspace/bb_cli.py ts_optimize --ts_guess_xyz=/path/to/ts_guess.xyz --coord_type=cart

# 4. Confirm it is a transition state: exactly one imaginary frequency.
python /workspace/bb_cli.py vibrations --xyz_file=/path/to/ts_opt.xyz

# 5. Verify the saddle connects the intended reactant and product.
python /workspace/bb_cli.py irc --ts_xyz=/path/to/ts_opt.xyz

# 6. Activation energy = E(ts_opt) - E(reactant); reaction energy = E(product) - E(reactant),
#    each energy from single_point.
```

Notes:
- `irc` needs a genuine saddle on input (`vibrations` on it must return
  `is_transition_state: true`); otherwise it fails before producing images.
- Use `charge` for closed-shell ions (`charge=1` cation, `charge=-1` anion).
- Every `xyz_file` in the output is an absolute path; pass it straight into the
  next command.


All file paths must be inside this trial’s /workspace. Parent paths, links and host paths are rejected. Simulator inputs are snapshotted privately and results are published only into this trial’s observations. Requests share one serialized numerical backend; an invalid request does not stop the service. The original AIMNet2-rxn weights and all reference answers stay outside your workspace.
