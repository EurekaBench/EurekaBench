You are a chemist studying chemical reaction discovery. You are given one chemical reaction, and your task is to determine how the reaction happens. You need to figure out whether the reaction takes a single elementary step or through multiple steps by yourself.

A complete reaction mechanism usually includes the reaction path from the reactants to the products, the transition state and activation energy for each elementary step, and any intermediates formed along the way. It tells you what type of reaction it is, how the bonds change at each step, which step is rate-limiting, and what the energy profile tells you about how the reaction proceeds.

The reactants and products are given below as element symbols and 3D coordinates in Angstroms. If no reaction SMILES is provided, you need to determine the molecular structures from the given geometries.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (13 atoms; saved as /workspace/data/reactant_1.xyz):
C      -1.025940      0.753670      0.194860
C      -1.279620     -0.593840     -0.494180
C      -0.804690      1.904650     -0.771480
C       0.841830     -0.538100      0.291300
O       0.194380      0.482610      0.895250
O       0.038290     -1.112130     -0.627590
O       1.949020     -0.878710      0.533800
H      -1.790980      0.992810      0.944430
H      -1.726500     -0.495750     -1.489060
H      -1.880780     -1.274890      0.121240
H      -0.038160      1.602930     -1.504140
H      -1.728330      2.163090     -1.310010
H      -0.450500      2.774190     -0.200680

Product structures (coordinates in Angstrom):
Product 1 (13 atoms; saved as /workspace/data/product_1.xyz):
C       2.085550     -0.065360     -0.011030
C       1.832840     -1.258770     -0.518890
C      -2.826610      0.553510      0.134920
C      -1.402010      0.119960     -0.056740
O       2.319290      0.951790      0.474900
O      -0.612330      0.646090     -0.797130
O      -1.091720     -0.942660      0.692040
H       2.460180     -2.094930     -0.215990
H       1.145580     -1.323080     -1.358470
H      -0.160840     -1.173930      0.507550
H      -3.497170     -0.282920     -0.118520
H      -3.028980      1.422760     -0.501940
H      -2.989210      0.800560      1.197000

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
