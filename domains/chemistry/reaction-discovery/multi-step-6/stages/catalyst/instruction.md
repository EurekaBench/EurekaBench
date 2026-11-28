You are a chemist studying chemical reaction discovery. Another chemist has already found the correct mechanism for the chemical reaction below without a catalyst. Your task is to find the most appropriate catalyst to lower the activation energy of this reaction as much as possible. Support your choice with the catalyzed transition state and its activation energy.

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
