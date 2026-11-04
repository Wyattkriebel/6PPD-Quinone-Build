# 6PPD-Quinone-Build

A workflow that designs protein candidates for binding **6PPD-quinone** — the
tire-rubber transformation product that kills coho salmon at sub-µg/L
concentrations in road runoff.

Everything runs on a laptop CPU with no GPU, no pre-trained model weights
and no licences: `make setup && make all`. The docking engine is implemented
in-repo, so no external binary is *required* — but where the official
AutoDock Vina binary is available, stage 9 cross-checks against it and uses
it to arbitrate the design conclusion.

## What this produces

A specific, testable binding candidate: a parent scaffold, an explicit
mutation list, the full designed sequence, a 3-D model of the complex, and a
predicted selectivity against the near-identical parent compound 6PPD —
together with a bench plan for testing it and an explicit account of what
the numbers can and cannot support.

### The candidates

Two, because absolute performance and design-attributable gain land on
different proteins — and conflating those would misrepresent the result.
All numbers below are from the **official AutoDock Vina v1.2.7 binary**
re-docking both ligands into both structures with its own search
(exhaustiveness 32, 3 seeds, spread ≤0.07 kcal/mol).

| | 6PPD-Q wild type | 6PPD-Q designed | Δaffinity | selectivity wt → designed |
|---|---|---|---|---|
| **1RBP + M73N** | −9.73 | **−9.78** | −0.05 | −0.76 → **−0.82** |
| **4IAW + V167W, A40R, F123Y, Y106F** | −7.41 | **−8.29** | **−0.87** | −0.47 → **−0.86** |

* **Best absolute predicted binder: 1RBP (human RBP4) + M73N** — but its
  gain over wild type is only −0.05, so **nearly all of that performance is
  inherited from the natural scaffold, not contributed by the design.**
* **Largest design-attributable gain: 4IAW (an engineered lipocalin-2
  Anticalin) + four mutations** — −0.87 kcal/mol affinity and −0.39
  selectivity over its own wild type. This is where pocket redesign actually
  moved something.

### The mechanism does not hold up

Stage 12 re-checked the hydrogen bonds with explicit hydrogens and an angular
criterion, instead of the heavy-atom distance window the design objective
had been rewarding. The result is a **negative** one and it is reported as
such:

| structure | claimed (distance only) | verified | refuted |
|---|---|---|---|
| 1RBP designed | 4 | 1 | 3 |
| 4IAW designed | 4 | 0 | 3 |

Asn73 — the entire stated rationale for the 1RBP M73N design — is refuted at
D–H···O angles of 48° and 94°. These are amide and guanidinium donors whose
hydrogen positions are fixed by planarity, so that is a verdict, not an
artefact of hydrogen placement. The single verified hydrogen bond in 1RBP
(Arg121) is present in the wild type too.

So the carbonyl-recognition story that motivated the whole design is **not
supported by the models as built.** The Vina affinity change for 4IAW stands
— it comes from shape and packing, not from these contacts — but the
selectivity rationale, which rested on reading the two carbonyls that 6PPD
lacks, does not.

Short MD (0.5 ns x 2 replicas, Amber14/GBn2) agrees. Of 4IAW's four
designed side chains only F123Y holds its modelled rotamer; **A40R — the
residue credited with the carbonyl hydrogen bond — swings freely** (chi1 sd
46–70 degrees), and the V167W indole moves ~4 A. The fold itself is fine:
CA RMSD and pocket volume match the wild type, so this is not a stability
problem, just bulky side chains not staying where a rotamer library put
them.

### The ligand is racemic, and one scaffold cares

6PPD-quinone has an unspecified stereocentre; the contaminant is racemic.
Stages 1–9 unknowingly docked racemic ensembles. Resolving them:

| structure | (R) | (S) | preference |
|---|---|---|---|
| 1RBP designed | −7.97 | −9.42 | **(S) by 1.45** |
| 4IAW designed | −7.81 | −7.64 | (R) by 0.17 |

1RBP discriminates between enantiomers by more than any design effect in this
project. On racemate only ~half the ligand is the good binder, worth ~0.4
kcal/mol on an apparent Kd. 4IAW is indifferent, which makes it the cleaner
candidate to interpret.

Scores are AutoDock Vina units. They rank candidates; **they are not
predicted binding free energies and no Kd is claimed.** Full numbers are in
**[docs/04-results.md](docs/04-results.md)**; the bench path is in
**[docs/05-validation-plan.md](docs/05-validation-plan.md)**.

### The methodological result

Worth stating separately, because it is the most transferable finding here:
**only 1 of 9 and 4 of 11 proposed mutations survived blind re-docking.**
Scoring candidate side chains against a frozen ligand pose is systematically
over-optimistic — it rewards carving the pocket to fit one particular pose,
and it rewards building walls where the counter-ligand's frozen pose happens
to sit. Re-docking after every accepted mutation separates the real gains
from the artefacts, and most proposals do not survive it.

A second lesson came from installing the reference binary: a one-line atom
typing error (sulfur-bonded carbons, below) survived four internal
validation checks and was caught only by comparing against Vina itself.
It had inverted the scaffold comparison — before the fix the workflow
preferred 1RBP and found almost no design gain anywhere; after it, the
4IAW redesign came out as the real success. **Reimplementing a published
method is not the same as validating it against the implementation.**

## Pipeline

| stage | script | what it does |
|---|---|---|
| 0 | `00_build_rotamers.py` | harvest a side-chain rotamer library from sub-Å structures |
| 1 | `01_prep_ligand.py` | build + validate 6PPD-quinone against PubChem; conformers; pharmacophore |
| 2 | `02_validate_docking.py` | re-dock crystal ligands to prove the engine works |
| 3 | `03_screen_scaffolds.py` | detect pockets, dock into a scaffold panel, rank |
| 4 | `04_design.py` | redesign the winning pocket, validating each mutation by blind re-docking |
| 5 | `05_prepare_denovo.py` | *(optional)* inputs for the GPU de-novo track; ranks its output |
| 6 | `06_report.py` | regenerate `docs/04-results.md` from the stage JSON |
| 7 | `07_rebuild_structure.py` | rebuild a designed structure from its report, with a provenance check |
| 8 | `08_evaluate.py` | matched multi-seed head-to-head evaluation |
| 9 | `09_vina_crosscheck.py` | verify the scoring function against the official Vina binary, and let real Vina arbitrate the design |

The docking engine (`ppdq/scoring.py`, `ppdq/dock.py`) is a from-scratch
numpy implementation of the published AutoDock Vina scoring function, with
pose search as a batched rigid-body minimiser running analytic forces off
precomputed grids. Pocket detection (`ppdq/pocket.py`) is LIGSITE-style
buriedness. Rotamers (`ppdq/rotamers.py`) are harvested from real crystal
structures rather than hard-coded, so every graftable conformation is one
that has been observed.

## Quickstart

```bash
make setup          # venv + editable install
make test           # unit tests, no network
make all            # stages 0-4; downloads ~30 PDB entries on first run
```

Individual stages: `make ligand`, `make validate`, `make screen`, `make design`.

### Optional: the Vina cross-check (stage 9)

Stage 9 verifies the in-repo scoring function against the reference
implementation and lets real Vina arbitrate the design. It needs the
official binary, which is **not vendored here**. Download the release for
your platform from
[AutoDock-Vina v1.2.7](https://github.com/ccsb-scripps/AutoDock-Vina/releases/tag/v1.2.7),
place it at `tools/vina`, and verify it against the pinned hashes:

```bash
shasum -a 256 tools/vina        # compare against tools/vina.lock.json
chmod +x tools/vina
make vina
```

`tools/vina.lock.json` records the SHA-256 of the official release asset for
each platform, so a copy from anywhere can be checked before it is trusted.
PDBQT preparation uses Meeko (`pip install meeko prody gemmi`).

To design on a different scaffold:

```bash
./.venv/bin/python -I scripts/04_design.py --scaffold 4IAW
```

## How much to trust it

The workflow validates itself at four points rather than asking to be taken
on faith:

* **The scoring function is verified against the reference implementation.**
  Stage 9 re-scores every pose with the official AutoDock Vina v1.2.7 binary:
  **Pearson r = 1.0000, mean absolute difference 0.002 kcal/mol** over 20
  poses — agreement to within PDBQT coordinate rounding.
* **Pose recovery**: four crystallographic ligands stripped from their own
  structures and re-docked blind, **4/4** recovered as the top-ranked pose.
* **The pocket detector** is checked against crystallographic ligand
  positions in the same structures it analyses (5/6 recovered; the one
  "miss" is a cofactor, correctly).
* **Rotamer grafting** is checked geometrically: frame round-trip exact to
  2 × 10⁻⁶ Å, grafted CA–CB 1.532 ± 0.005 Å vs ideal 1.53 Å, N–CA–CB
  110.9 ± 0.4° vs ~110.5°. The designed structures are also accepted by an
  independent toolchain (Meeko/ProDy template matching).

**The design conclusion is arbitrated by real Vina, not by the in-repo
engine**, because the in-repo search proved intermittently unreliable in the
designed pocket. See `docs/04-results.md`.

What it does **not** do, stated up front:

* **Vina units are not binding free energies.** Candidates are ranked, not
  quantified. No Kd is predicted.
* **Rigid backbone**, no relaxation after mutation.
* **No physical solvation model.** Desolvation of buried charges is handled
  by an explicit approximate penalty, added after the first design run
  proposed burying two carboxylates in a lipid calyx.
* **No prediction of expression, folding, stability or aggregation.**
* Mutations are selected with the same function that scores them. Blind
  re-docking at each acceptance step and the 6PPD counter-screen reduce this
  circularity but do not eliminate it; independent rescoring (Rosetta, FEP,
  MM-GBSA) is the proper next step before synthesis.

Four bugs found by these checks are worth knowing about if you reuse the
code, and all are pinned by tests:

1. Vina's 8 Å cutoff applies to the **centre-to-centre** distance, not the
   surface distance. Applying it to the latter biases every score downwards.
2. A carbon bonded to **any heteroatom** is polar, and sulfur counts — so
   methionine CG/CE and cysteine CB are not hydrophobic. Only the reference
   binary caught this: it inflated scores by up to 0.3 kcal/mol, entirely in
   methionine-lined pockets. Fixing it took agreement from 0.069 to 0.002
   kcal/mol and crystal-pose recovery from 3/4 to 4/4.
3. Swapping a side chain while leaving the backbone labelled with the
   wild-type residue name yields a chimeric residue, which every PDB parser
   collapses back to wild type — so the written structures silently contained
   no mutations at all.
4. An uncapped selectivity term is **gameable**: with the counter-ligand pose
   frozen, the optimiser grew a tryptophan straight into the 6PPD pose and
   claimed +30 kcal/mol of "selectivity" for a clash a flexible ligand would
   just avoid. Capping it, and validating each mutation by re-docking, fixed
   it.

## Layout

```
src/ppdq/        ligand, pdbtools, ccd, scoring, dock, pocket, rotamers,
                 design, denovo
tools/           AutoDock Vina binary + vina.lock.json (pinned SHA-256)
scripts/         numbered pipeline stages
tests/           unit tests (no network)
docs/            target rationale, scaffold choice, workflow, results, bench plan
structure/       6PPD and 6PPD-quinone structures
data/            cached PDB / CCD downloads, rotamer library (generated)
results/         stage outputs (generated)
```

## References

* Tian et al., *Science* **371**:185 (2021) — identification of 6PPD-quinone
  as the cause of coho salmon mortality in urban runoff.
* Trott & Olson, *J. Comput. Chem.* **31**:455 (2010) — AutoDock Vina
  scoring function.
* Hendlich, Rippmann & Barnickel, *J. Mol. Graph. Model.* **15**:359 (1997) —
  LIGSITE pocket detection.
* Krishna et al., *Science* **384**:eadl2528 (2024) — RFdiffusion all-atom.
* Dauparas et al., *Nat. Methods* **22**:717 (2025) — LigandMPNN.
* Eberhardt, Santos-Martins, Tillack & Forli, *J. Chem. Inf. Model.*
  **61**:3891 (2021) — AutoDock Vina 1.2.
* Structural data from the RCSB PDB; ligand identities from PubChem and the
  PDB Chemical Component Dictionary. PDBQT preparation by Meeko.

## Licence

MIT — see [LICENSE](LICENSE).
