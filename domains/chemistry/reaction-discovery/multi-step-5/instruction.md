You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (12 atoms; saved as /workspace/data/reactant_1.xyz):
C      -0.525930      1.047910      0.081860
C       0.944120      0.941520     -0.289950
C       1.543590     -0.248470      0.420840
O      -1.066090     -0.223020     -0.218130
O      -2.438580     -0.190940      0.091580
O       2.044790     -1.184650     -0.134160
H      -2.496890     -0.887860      0.757370
H      -0.655450      1.261990      1.155000
H      -1.038990      1.827830     -0.496940
H       1.472690     -0.212430      1.535740
H       1.462860      1.858530      0.021670
H       1.066680      0.793530     -1.368510

Product structures (coordinates in Angstrom):
Product 1 (12 atoms; saved as /workspace/data/product_1.xyz):
C      -0.912750      1.623520     -0.374020
C      -0.115790      0.628700      0.424740
C       1.308090      0.358490     -0.073390
O      -0.506550      0.072250      1.415260
O      -1.228500     -1.478620     -0.863500
O       1.713030     -0.748700     -0.293140
H      -0.541130     -1.770170     -0.256820
H      -1.059570     -1.981920     -1.662090
H      -0.608660      1.619170     -1.428140
H       1.948560      1.258430     -0.233110
H      -1.970330      1.359700     -0.285970
H      -0.747920      2.632120      0.031610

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
