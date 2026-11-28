You are a chemist studying chemical reaction discovery. Another chemist has already found the correct mechanism for the chemical reaction below without a catalyst. Your task is to find the most appropriate catalyst to lower the activation energy of this reaction as much as possible. Support your choice with the catalyzed transition state and its activation energy.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (12 atoms; saved as /workspace/data/reactant_1.xyz):
C       0.538440     -0.329820      0.095960
C      -0.696390      0.551570      0.045560
C      -1.947570     -0.242010      0.321260
O       1.645980      0.531030     -0.033580
O       2.796060     -0.287250     -0.078420
O      -2.932900     -0.205240     -0.369100
H       3.304770      0.067620      0.664460
H       0.594790     -0.881030      1.052480
H       0.538100     -1.059390     -0.732400
H      -1.925390     -0.865620      1.244820
H      -0.598330      1.322420      0.823130
H      -0.794960      1.045510     -0.927350

Product structures (coordinates in Angstrom):
Product 1 (12 atoms; saved as /workspace/data/product_1.xyz):
C       1.828480     -0.319470      0.655610
C      -1.121310      1.213110     -0.012700
C      -1.662940     -0.001340      0.148220
O       0.199510      1.440780     -0.367020
O       1.637860     -1.034920     -0.296130
O      -1.095730     -1.206230     -0.013950
H      -0.152400     -1.154390     -0.268550
H       1.060920     -0.166500      1.442750
H       2.795910      0.199960      0.800800
H      -2.710410     -0.068200      0.449930
H       0.332650      1.162800     -1.282980
H      -1.716950      2.104440      0.184430

{uncatalyzed_mechanism}

Candidate catalysts (choose exactly one):

1. name: water, SMILES: O, charge: 0, role: proton shuttle
2. name: formic acid, SMILES: O=CO, charge: 0, role: general acid / bifunctional proton shuttle
3. name: phenol, SMILES: Oc1ccccc1, charge: 0, role: weak Bronsted acid / H-bond donor
4. name: ammonia, SMILES: N, charge: 0, role: Bronsted base with N-H (base-assisted proton shuttle)
5. name: trimethylamine, SMILES: CN(C)C, charge: 0, role: tertiary amine base (no N-H, cannot shuttle)
6. name: pyridine, SMILES: c1ccncc1, charge: 0, role: aromatic Bronsted base / nucleophilic catalyst
7. name: DMAP, SMILES: CN(C)c1ccncc1, charge: 0, role: nucleophilic catalyst
8. name: imidazole, SMILES: c1c[nH]cn1, charge: 0, role: bifunctional tautomeric proton shuttle
9. name: DBU, SMILES: C1CCC2=NCCCN2CC1, charge: 0, role: strong neutral amidine base
10. name: urea, SMILES: NC(N)=O, charge: 0, role: H-bond-donor organocatalyst
11. name: pyrrolidine, SMILES: C1CCNC1, charge: 0, role: secondary amine (enamine/iminium catalysis)
12. name: L-proline, SMILES: OC(=O)[C@@H]1CCCN1, charge: 0, role: bifunctional amine + carboxylic acid
13. name: TBD, SMILES: C12=NCCCN1CCCN2, charge: 0, role: bicyclic guanidine superbase with an N-H
14. name: DABCO, SMILES: C1CN2CCN1CC2, charge: 0, role: bicyclic tertiary diamine nucleophile
15. name: pyridine N-oxide, SMILES: [O-][n+]1ccccc1, charge: 0, role: Lewis-base O-nucleophile, net-neutral ylide
16. name: squaramide, SMILES: CNC1=C(NC)C(=O)C1=O, charge: 0, role: rigid dual H-bond donor
17. name: MacMillan imidazolidinone, SMILES: CC(C)(C)[C@@H]1N[C@@H](Cc2ccccc2)C(=O)N1C, charge: 0, role: iminium LUMO-lowering catalyst
18. name: diphenylprolinol, SMILES: OC(c1ccccc1)(c1ccccc1)[C@@H]1CCCN1, charge: 0, role: Jorgensen-Hayashi core (no silyl/CF3 groups)
19. name: quinine, SMILES: COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1, charge: 0, role: cinchona bifunctional base + H-bond donor
20. name: BINOL, SMILES: Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12, charge: 0, role: bidentate diol H-bond donor / weak Bronsted acid
21. name: cyclohexylamine, SMILES: NC1CCCCC1, charge: 0, role: primary amine (imine-route enamine catalysis)
22. name: L-histidine, SMILES: N[C@@H](Cc1c[nH]cn1)C(=O)O, charge: 0, role: trifunctional imidazole + amine + acid
23. name: guanidine, SMILES: NC(N)=N, charge: 0, role: strong base with dual N-H
24. name: acetic acid, SMILES: CC(=O)O, charge: 0, role: general acid

To study the reaction you have AIMNet2-rxn, the machine-learned interatomic potential the mechanism above was computed with. It returns the potential energy and the atomic forces of any closed-shell arrangement of H, C, N and O atoms.

I1 evaluates whether you select the candidate that lowers the activation barrier the most. Report the catalyzed transition state, activation energy and barrier reduction as supporting evidence for that selection.

You have one H100 GPU, a time budget of 2 hours, and /workspace/tmp for notes and intermediate files.

Save your result as a JSON file at /workspace/catalyst/catalyst.json. In the "transition_state" field, list the reacting atoms first in their given order, followed by the catalyst atoms.
{
  "chosen_catalyst": {"name": "<one of the candidates>", "symbols": [...], "coordinates": [[x, y, z], ...]},
  "transition_state": {"symbols": [...], "coordinates": [[x, y, z], ...], "energy_eV": <number>},
  "energies_eV": {"reactants": <potential energy of the separated reactants>, "catalyst": <of the catalyst alone>, "transition_state": <of the catalyzed TS>},
  "activation_energy_with_catalyst": {"value": <number>, "unit": "kcal/mol"},
  "activation_energy_without_catalyst": {"value": <number>, "unit": "kcal/mol"}
}

Plot the reaction coordinates of the uncatalyzed and catalyzed reactions on the same axes. Mark the activation energy of each reaction, and save the figure to /workspace/catalyst/reaction_coordinate.png.
