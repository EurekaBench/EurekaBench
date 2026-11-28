You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (17 atoms; saved as /workspace/data/reactant_1.xyz):
C      -0.998050     -0.973120     -0.025160
C      -2.079440      0.111700     -0.031530
C       2.506930      0.136230     -0.230340
C      -1.756400      1.247320     -0.998380
C       0.313520     -0.364260      0.401080
O       1.261200     -0.483480     -0.537770
O       0.495000      0.209270      1.442520
H      -1.251550     -1.757820      0.698800
H      -0.879720     -1.427720     -1.015170
H      -3.042790     -0.348610     -0.292670
H      -2.173330      0.506230      0.988100
H       3.158960     -0.049740     -1.082800
H       2.369620      1.215240     -0.070220
H       2.934580     -0.295950      0.681060
H      -0.829900      1.761640     -0.707640
H      -2.559750      1.994960     -1.008790
H      -1.624500      0.873910     -2.020250

Product structures (coordinates in Angstrom):
Product 1 (17 atoms; saved as /workspace/data/product_1.xyz):
C      -0.685460      0.748450     -0.774100
C       0.572650      0.611150      0.052120
C       2.705280     -0.359110      0.126510
C      -0.244320     -0.333490      1.005700
C      -1.344310     -0.124900      0.006040
O       1.589690     -0.041180     -0.658790
O      -2.542810     -0.712150      0.016500
H      -1.292100      2.666100      1.232650
H      -0.905780      1.283970     -1.694490
H      -1.288530      3.105670      1.849940
H       0.960590      1.524480      0.535760
H       3.182190      0.545080      0.542670
H       3.428120     -0.875590     -0.514170
H       2.439730     -1.024500      0.965150
H      -3.049120     -0.422620     -0.750260
H       0.150130     -1.355120      1.059410
H      -0.451180      0.053830      2.010530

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
