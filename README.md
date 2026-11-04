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

### The candidate

**An engineered lipocalin-2 Anticalin (PDB 4IAW) carrying A40R and T52R,
plus a rotamer repack of the native Gln33.** Two substitutions.

Measured by the **official AutoDock Vina v1.2.7 binary** re-docking both
ligands into both structures with its own search (exhaustiveness 32, 3 seeds,
spread 0.02 kcal/mol):

| | 6PPD-Q | 6PPD | selectivity |
|---|---|---|---|
| wild type 4IAW | −7.41 | −6.94 | −0.47 |
| **designed** | **−8.24** | −7.34 | **−0.90** |

* **Affinity improves by 0.83 kcal/mol** and **selectivity roughly doubles**,
  both reproducible to 0.02 kcal/mol across seeds.
* **The mechanism is verified, not asserted.** An independent audit using
  Meeko-placed hydrogens finds **Arg40 NH2 donating to a quinone carbonyl at
  H···O 1.75 Å and D–H···O 168.5°** — a near-ideal hydrogen bond. The
  guanidinium group is planar, so those hydrogen positions are fixed by
  geometry rather than chosen, which makes this a conclusive measurement.
  The wild type has **zero** verified hydrogen bonds to either carbonyl.
* The bond is to a carbonyl **6PPD does not possess**, which is the whole
  selectivity rationale, now realised rather than claimed.

**The honest limitation:** short MD (0.5 ns x 2 replicas) shows Arg40's side
chain sampling widely (chi1 sd 43-56 deg, RMSD up to 8 A) while the fold
itself stays put. The hydrogen bond is geometrically real and reachable, but
a long arginine will form it transiently and pay entropy to hold it, so a
number measured on one static pose is an upper bound. Pinning the
guanidinium with a neighbouring acidic residue, or taking the shorter
asparagine route available in an alternative pose, is the obvious follow-up.

Scores are AutoDock Vina units. They rank candidates; **they are not
predicted binding free energies and no Kd is claimed.** A selectivity of
0.90 kcal/mol is about 4-fold — real, reproducible, mechanistically
explained, and still well short of what a field sensor needs. Full numbers in
**[docs/04-results.md](docs/04-results.md)**; bench path in
**[docs/05-validation-plan.md](docs/05-validation-plan.md)**.

### How it was reached, after a failure

The first redesign round produced larger apparent gains with **no real
mechanism**: an audit with explicit hydrogens refuted almost every hydrogen
bond it claimed, including the one the whole design rested on (48° and 94°).
Three changes turned that around, and they are the transferable part:

1. **A directional hydrogen-bond term in the objective.** Vina's own
   hydrogen-bond term is a function of distance *only* — it has no angular
   dependence — so optimising it, even at r = 1.0000 against the reference
   binary, cannot produce directional recognition. `ppdq/hbond.py` places
   polar hydrogens explicitly and scores distance *and* angle.
2. **Choosing the binding mode, not just the positions.** With geometry in
   the objective, the best-scoring pose turned out to present its carbonyls
   where nothing could reach them. A survey over all poses within
   1.5 kcal/mol × every position × every donor type × every rotamer
   (`--design-pose addressable`) found modes where both carbonyls are
   reachable. An unreachable carbonyl cannot be recognised at any cost.
3. **Anchoring rather than weighting.** A hydrogen-bond reward worth
   2.5 kcal/mol loses to packing terms worth five, so the scan kept trading
   recognition away. `--anchor-hbonds` forces the reaching mutations in as a
   constraint; `--anchor-donors rigid` restricts them to donors whose
   hydrogens are fixed by planarity, after MD showed that Lys and Thr
   anchors are floppy enough to make their bonds transient.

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
