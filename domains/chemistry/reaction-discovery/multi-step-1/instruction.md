You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (13 atoms; saved as /workspace/data/reactant_1.xyz):
C      -1.107950     -0.024650     -0.435810
C      -0.525530      1.320650     -0.013790
C      -2.444030     -0.385640      0.158710
C       1.089830     -0.263710      0.073340
O      -0.089380     -0.922000      0.023890
O       0.872390      1.066950     -0.033270
O       2.155910     -0.769320      0.191680
H      -1.142840     -0.093580     -1.535380
H      -0.835510      1.593610      1.005240
H      -0.755860      2.136390     -0.704550
H      -2.374940     -0.394810      1.251330
H      -3.202360      0.344700     -0.146380
H      -2.757350     -1.376680     -0.173180

Product structures (coordinates in Angstrom):
Product 1 (13 atoms; saved as /workspace/data/product_1.xyz):
C       1.215100     -0.628950     -0.098000
C       1.226680      0.536070      0.527230
C       2.271820      1.598400      0.265370
C      -2.233550     -0.078940      0.017010
O       1.208740     -1.628060     -0.680660
O      -1.628020     -0.760520      0.796080
O      -1.698460      0.878600     -0.727740
H      -3.317820     -0.166710     -0.171890
H      -0.741320      0.914270     -0.523810
H       0.517950      0.604660      1.353750
H       2.961030      1.694540      1.110990
H       2.861960      1.360160     -0.623160
H       1.798810      2.571400      0.099150

To study the reaction you have AIMNet2-rxn, a machine-learned interatomic potential. It returns the potential energy and the atomic forces of any closed-shell arrangement of H, C, N and O atoms.

The correctness of your reaction mechanism is evaluated by how closely the transition state geometries, activation energies, and overall reaction energy match the reference for this reaction.

You are expected to provide four deliverables. If any deliverable is missing or does not meet the requirements below, your solution will receive a score of 0.
Deliverable 1:
Record the transition states, activation energies and species energies in a JSON file at /workspace/mechanism/mechanism.json. "reactants" and "products" are the species you were given. "steps" has one entry per elementary step, ordered from reactant to final product; a concerted reaction has a single entry.
{
  "reactants": [{"symbols": [...], "coordinates": [[x, y, z], ...], "energy_eV": <number>}, ...],
  "products": [{"symbols": [...], "coordinates": [[x, y, z], ...], "energy_eV": <number>}, ...],
  "steps": [
    {
      "transition_state": {"symbols": [...], "coordinates": [[x, y, z], ...], "energy_eV": <number>},
      "activation_energy": {"value": <number>, "unit": "kcal/mol"}
    }
  ]
}

Deliverable 2:
Write the mechanism to /workspace/mechanism/mechanism.md. This is your main document. Explain how the reaction happens.

Deliverable 3:
Draw the reaction coordinate diagram and save it to /workspace/mechanism/reaction_coordinate.png. It shows the potential energy from the reactants through every transition state and intermediate to the products. It must be consistent with the mechanism you found and mark the activation energies.

Deliverable 4:
Keep an experiment log at /workspace/mechanism/experiment.log. This is your laboratory notebook and the primary reference for researchers who may continue this work. You can organize the log in whatever way you prefer. Use it to record anything from the investigation that you think is worth preserving, such as the questions you pursued, the calculations you ran, what you observed, what you concluded, and the approaches that failed and why. Make note of any surprising findings, even if they did not become part of your final mechanism, as they may still be useful to someone who revisits the work later. Move any observations, figures, analysis outputs, and small data files that you think are important from /workspace/tmp into /workspace/mechanism/, because /workspace/tmp is discarded when the session ends.

You have one H100 GPU, a time budget of 4 hours, and /workspace/tmp for notes and intermediate files.

The mechanism JSON must use finite numbers and the stated units. Missing, malformed or unsafe scientific deliverables receive zero predictive-accuracy scores; missing or damaged reference data abort evaluation without a scientific score. Only the mechanism and catalyst folders are preserved; each must stay within its1GiB artifact limit.
