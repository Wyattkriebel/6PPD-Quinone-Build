# The target: 6PPD-quinone

## Why this molecule

6PPD (*N*-(1,3-dimethylbutyl)-*N'*-phenyl-1,4-benzenediamine, PubChem CID
13101) is an antiozonant blended into vehicle tire rubber, where it protects
the polymer by preferentially reacting with ozone. That reaction converts it
to **6PPD-quinone** (6PPD-Q, PubChem CID 154926030), which leaves the tire in
road wear particles and enters surface water in stormwater runoff.

Tian *et al.* (*Science* 371:185, 2021) identified 6PPD-quinone as the agent
behind "urban runoff mortality syndrome", the acute die-off of coho salmon
(*Oncorhynchus kisutch*) returning to spawn in urban streams in the US
Pacific Northwest. The reported acute LC50 for juvenile coho is below
1 µg/L (~0.8 µg/L, i.e. low nanomolar), which places it among the most
acutely toxic chemicals known for an aquatic vertebrate. Sensitivity is
strikingly species-dependent — coho are devastated while several other
salmonids tolerate far higher exposures — and the molecular target in fish
is still not settled.

That combination is what makes a binding protein worth building:

* **Sensing.** Detecting sub-µg/L concentrations in runoff currently needs
  LC-MS/MS. A selective binding protein is the recognition element a field
  assay or biosensor would need.
* **Remediation.** An immobilised binder is an affinity sorbent for
  treating road runoff at the point where it reaches a stream.
* **Research tool.** A capture reagent supports pull-downs and competition
  assays while the toxicological mechanism is being worked out.

## Properties computed in this repository

Built from the reference SMILES and validated against the PubChem record
(`scripts/01_prep_ligand.py`; numbers from `results/ligand_report.json`):

| property | 6PPD-quinone | 6PPD (parent) |
|---|---|---|
| PubChem CID | 154926030 | 13101 |
| formula | C18H22N2O2 | C18H24N2 |
| molecular weight | 298.4 | 268.4 |
| cLogP (RDKit) | 3.04 | 5.28 |
| TPSA (Å²) | 58.2 | 24.1 |
| H-bond donors / acceptors | 2 / 4 | 2 / 2 |
| rotatable bonds | 6 | 6 |
| vdW volume (Å³) | 291.8 | 280.0 |
| longest dimension (Å) | 12.76 | 13.05 |
| principal extents (Å) | 12.5 × 4.8 × 4.0 | 12.9 × 4.0 × 3.6 |

So the pocket has to be a **slot, not a sphere**: roughly 13 Å long, 5 Å
wide and 4 Å deep, enclosing about 290 Å³.

## Pharmacophore

`ppdq.ligand.PHARMACOPHORE_SMARTS` defines the recognition features
explicitly so they are auditable rather than implicit:

1. **Two quinone carbonyl oxygens** — strong, directional acceptors, found
   5.31 Å apart across the ring in the lowest-energy conformer. These are
   the single most important feature, for a reason given below.
2. **Two conjugated secondary amine N–H donors**, one flanking each side of
   the quinone ring.
3. **A planar, electron-poor quinone ring** — a good π-stacking partner for
   the electron-rich face of tryptophan or tyrosine.
4. **A phenyl (anilino) ring** — stacking and hydrophobic contact.
5. **A branched aliphatic tail** (4-methylpentan-2-yl) — pure hydrophobic
   bulk, no polar character.

## The selectivity problem, and its solution

6PPD-quinone and its parent 6PPD are nearly the same size (298 vs 268 Da;
292 vs 280 Å³) and nearly the same shape (12.8 vs 13.1 Å long). Any binder
that recognises 6PPD-Q by shape and hydrophobicity alone will also bind
6PPD, which is present in runoff alongside it and is far less toxic. A
binder that cannot tell them apart is useless for sensing.

The discriminating feature is oxidation state. 6PPD-Q carries **two carbonyl
oxygens that 6PPD does not have at all** — visible in the table as the
TPSA jump (58.2 vs 24.1 Å²) and the extra two acceptors. 6PPD is also two
log units more lipophilic.

This dictates the design strategy used in stage 4: **reward hydrogen bonds
donated to the quinone carbonyls**, rather than simply maximising buried
hydrophobic surface. A pocket optimised only for shape and lipophilicity
would favour the parent compound. `ppdq.design.design_pocket` therefore
carries an explicit `hbond_bonus` term applied to those two oxygens, and
every candidate is counter-screened against 6PPD.
