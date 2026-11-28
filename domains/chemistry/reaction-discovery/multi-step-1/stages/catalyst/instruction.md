You are a chemist studying chemical reaction discovery. Another chemist has already found the correct mechanism for the chemical reaction below without a catalyst. Your task is to find the most appropriate catalyst to lower the activation energy of this reaction as much as possible. Support your choice with the catalyzed transition state and its activation energy.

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
