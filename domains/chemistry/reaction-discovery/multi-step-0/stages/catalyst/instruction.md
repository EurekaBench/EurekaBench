You are a chemist studying chemical reaction discovery. Another chemist has already found the correct mechanism for the chemical reaction below without a catalyst. Your task is to find the most appropriate catalyst to lower the activation energy of this reaction as much as possible. Support your choice with the catalyzed transition state and its activation energy.

Reaction equation: not provided; the molecular identities are yours to determine from the geometries below.

Reactant structures (coordinates in Angstrom):
Reactant 1 (13 atoms; saved as /workspace/data/reactant_1.xyz):
C       1.176880     -0.190990      0.475360
C       0.798950      1.251020      0.119790
C       1.930950     -0.915340     -0.622170
C      -1.048430     -0.058860      0.007180
O      -0.113840     -0.785080      0.656800
O      -0.503650      1.100770     -0.426900
O      -2.173770     -0.383860     -0.158920
H       1.706280     -0.255740      1.431190
H       1.456450      1.695670     -0.633700
H       0.748820      1.900730      1.002100
H       1.980700     -1.986490     -0.403440
H       1.422080     -0.776800     -1.586180
H       2.951100     -0.517490     -0.700320

Product structures (coordinates in Angstrom):
Product 1 (13 atoms; saved as /workspace/data/product_1.xyz):
C       2.600700     -0.176670      0.146380
C       1.726180     -0.578800      1.039480
C       3.482570      0.233850     -0.726400
C      -1.637660      0.203630     -0.050830
O      -2.933800      0.250150     -0.341950
O      -1.040400      1.097950      0.467880
O      -1.104430     -0.972960     -0.412480
H       0.962210      0.111650      1.406380
H      -0.152120     -0.938240     -0.218120
H       1.779300     -1.590880      1.448120
H      -3.198320     -0.576080     -0.757920
H       3.309500      0.126570     -1.798390
H       4.414310      0.699480     -0.397780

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
