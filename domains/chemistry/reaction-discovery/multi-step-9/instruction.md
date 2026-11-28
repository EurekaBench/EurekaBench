You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (13 atoms; saved as /workspace/data/reactant_1.xyz):
C       1.165660     -0.299280      0.458890
C       0.923470      1.172790      0.128540
C       1.751590     -1.096740     -0.682820
C      -1.033840      0.038810      0.023970
O      -0.168730     -0.744360      0.708450
O      -0.391120      1.145120     -0.412010
O      -2.174190     -0.203580     -0.171190
H       1.735600     -0.430560      1.387710
H       0.940360      1.811140      1.021470
H       1.612340      1.565260     -0.628190
H       2.770910     -0.754080     -0.905740
H       1.130840     -0.962640     -1.579040
H       1.780040     -2.162850     -0.433470

Product structures (coordinates in Angstrom):
Product 1 (13 atoms; saved as /workspace/data/product_1.xyz):
C       1.434530      0.539460     -0.412300
C      -0.000240      0.982800     -0.169040
C       1.412410     -0.852260      0.220140
C      -0.759880     -0.346460     -0.317770
O       0.099810     -1.351690     -0.061450
O      -0.188180      1.405250      1.165280
O      -1.906820     -0.510120     -0.591430
H       2.161990      1.214610      0.049520
H      -0.269510      2.360240      1.186550
H      -0.390420      1.706270     -0.894570
H       1.633430      0.463230     -1.489330
H       1.544620     -0.800890      1.307600
H       2.137640     -1.549690     -0.207610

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
