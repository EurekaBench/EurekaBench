You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (17 atoms; saved as /workspace/data/reactant_1.xyz):
C      -0.589150      1.067130      0.110070
C      -1.948370      0.577600      0.610780
C       2.727140     -0.502250     -0.115620
C      -2.733640     -0.221820     -0.424960
C       0.438300     -0.031970     -0.014160
O       1.684210      0.459270      0.009070
O       0.210970     -1.207770     -0.122230
H      -0.695760      1.524930     -0.887460
H      -0.160900      1.839520      0.762030
H      -1.795940     -0.029070      1.515750
H      -2.532970      1.456020      0.918260
H       2.607230     -1.080110     -1.038690
H       3.666330      0.056610     -0.127500
H       2.713180     -1.202340      0.738220
H      -3.707480     -0.529250     -0.023120
H      -2.915810      0.380280     -1.327280
H      -2.183460     -1.118980     -0.712100

Product structures (coordinates in Angstrom):
Product 1 (17 atoms; saved as /workspace/data/product_1.xyz):
C       2.035070     -0.581350     -0.371250
C      -1.175780     -1.147620      0.455000
C      -0.220330      1.948000      0.516820
C      -1.633350     -1.111110     -0.793080
C       0.863470     -0.071800     -0.001430
O       0.397330      1.109970     -0.451250
O       0.049020     -0.721560      0.887930
H       2.691400      0.000950     -1.011130
H       2.315850     -1.575590     -0.037350
H      -1.749360     -1.549350      1.289160
H      -1.193260      1.544400      0.830540
H      -2.273250      2.274530     -2.376140
H      -0.369330      2.916000      0.031010
H       0.429270      2.071190      1.393630
H      -1.709430      1.838070     -2.122820
H      -1.040600     -0.705760     -1.618660
H      -2.626290     -1.501990     -0.999350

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
