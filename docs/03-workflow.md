# The workflow

Ten stages. Everything through stage 4 runs on a laptop CPU in minutes, with
no external docking binary and no pre-trained weights; stage 5 is the
optional GPU track.

```
00_build_rotamers    harvest a rotamer library from sub-angstrom structures
01_prep_ligand       build + validate 6PPD-quinone, conformers, pharmacophore
02_validate_docking  re-dock crystal ligands; prove the engine works
03_screen_scaffolds  find pockets, dock into a scaffold panel, rank
04_design            redesign the winner's pocket, validating by blind re-dock
05 (optional)        RFdiffusion-AA / LigandMPNN de-novo track
06_report            regenerate docs/04-results.md from the stage JSON
07_rebuild_structure rebuild a design from its report; provenance check
08_evaluate          matched multi-seed head-to-head, in-repo engine
09_vina_crosscheck   verify scoring vs the official Vina binary; arbitrate
```

## Why the engine is written from scratch

The repository implements the AutoDock Vina scoring function (Trott & Olson,
*J. Comput. Chem.* 31:455, 2010) directly in numpy — published functional
form, published weights — in `ppdq/scoring.py`. Two reasons:

* **No external binary.** `pip install -e .` is the entire setup. Nothing has
  to be compiled, licensed or downloaded.
* **Auditability.** Every term that decides which mutation is accepted is
  visible in one 300-line file.

Terms act on the surface distance `d = r - (R_i + R_j)`:

| term | form | weight |
|---|---|---|
| gauss1 | exp(−(d/0.5)²) | −0.035579 |
| gauss2 | exp(−((d−3)/2)²) | −0.005156 |
| repulsion | d² for d < 0 | +0.840245 |
| hydrophobic | linear 1→0 over d = 0.5…1.5 Å | −0.035069 |
| hbond | linear 1→0 over d = −0.7…0 Å | −0.587439 |

with a torsional normalisation `score = inter / (1 + 0.058459 · N_rot)`.

Two implementation notes that cost real debugging time:

1. **The 8 Å cutoff applies to the centre-to-centre distance `r`, not to the
   surface distance `d`.** Applying it to `d` silently pulls in the 8–12 Å
   shell and biases every score downwards by a roughly constant amount. The
   bug was caught because grid-interpolated scores converged to a *constant*
   offset from the exact pairwise scores as the grid was refined, instead of
   converging to zero. `tests/test_scoring.py` pins this.
2. **Grid search, exact ranking.** Pose search runs on precomputed
   interaction grids, which carry ~0.15 kcal/mol of interpolation error at
   0.25 Å spacing. That is fine for driving a search and not fine for ranking
   candidates, so `dock.finalize` recomputes surviving poses without
   interpolation before they are ranked.

## Search

`ppdq/dock.py` docks a rigid conformer ensemble rather than building a
torsion tree: conformational freedom comes from the MMFF94s ensemble
generated in stage 1 (6PPD-quinone has six rotatable bonds, and 40 pruned
low-energy conformers cover that space adequately).

All (conformer × random start) placements are optimised **as one batch** with
analytic forces read off precomputed gradient maps. Orientation updates are
applied as incremental rotations, for which the torque *is* the exact
gradient — this sidesteps differentiating a global rotation parameterisation.
Each pose carries its own adaptive step length, grown on success and halved
on failure, then Metropolis-accepted perturbation rounds refine the result.

Replacing the original per-pose `scipy.optimize` loop with this batched
scheme took the validation suite from >15 minutes to **37 seconds**.

## Stage 2: does it actually work?

A scoring function is only worth trusting if it recovers known answers.
Four crystallographic ligands are stripped from their own structures and
re-docked blind into a box around the original site, scored by
symmetry-corrected RMSD (minimum over all graph automorphisms of the
ligand). Ligand topology comes from the RCSB Chemical Component Dictionary,
so connectivity, bond orders and atom names are authoritative and crystal
coordinates can be matched by name rather than guessed.

Results are in `docs/04-results.md`. One case is instructive: duroquinone in
1QRD initially "failed" at 4.1 Å because **Cibacron Blue, a competitive
inhibitor modelled at partial occupancy 3.0 Å away, was being included in the
receptor and blocking the site**. Removing it recovers the pose at 1.5 Å. But
FAD — a genuine stacking partner the site needs — is also 3.0 Å away, so no
distance threshold separates the two. Cofactor choice is therefore *curated
per case* in `scripts/02_validate_docking.py`, with the reasoning recorded
next to the data.

## Stage 3: pocket detection and scaffold screening

`ppdq/pocket.py` implements LIGSITE-style buriedness (Hendlich *et al.*,
*J. Mol. Graph. Model.* 15:359, 1997): a grid point is buried along a scan
axis when protein lies on both sides within range, and free points with ≥5
such events over the seven cubic axes are clustered into pockets.

Pockets are selected for ligand compatibility — enclosure and size ratio —
not raw volume, because the largest surface groove is often a
crystal-packing artefact while the lipocalin calyx is deep and enclosed.

Where a scaffold was solved with a ligand bound, the distance from the
detected pocket to that ligand validates the detector *in situ*. This also
caught a bug: a structure may hold several copies of its ligand, one per
chain, and averaging them all puts the "centroid" in empty space. The check
now compares against the nearest individual copy.

Every scaffold is screened against **both** 6PPD-quinone and 6PPD, because
selectivity, not affinity, is the hard part (see
`docs/01-target-and-pharmacophore.md`).

## Stage 4: pocket redesign

`ppdq/design.py` scans every pocket-lining position whose side chain faces
the ligand over the 17-residue design alphabet (Gly, Pro and Cys excluded)
× all observed rotamers. Each option is scored on its interaction with the
ligand plus its interaction with the fixed protein environment, which is
what supplies the steric-clash and packing penalty. Mutations are accepted
greedily against the wild-type side chain in its crystallographic
conformation, with repacking passes so accepted mutations are re-optimised
in each other's presence.

Rotamers are **harvested from real structures** (`ppdq/rotamers.py`) rather
than hard-coded: side chains are read in the local N–CA–C frame of each
residue and clustered, so grafting is a change of frame and every
conformation used has been observed in a crystal structure. Verified: frame
round-trip is exact to 2 × 10⁻⁶ Å, grafted CA–CB bonds are 1.532 ± 0.005 Å
against an ideal 1.53 Å, and N–CA–CB angles are 110.9 ± 0.4° against ~110.5°.

The selection objective adds an explicit reward per hydrogen bond donated to
a quinone carbonyl oxygen. This is the selectivity lever: those oxygens are
absent from 6PPD, so rewarding them discriminates in a way that maximising
buried hydrophobic surface cannot. The bonus is applied only to *selection*
and is reported separately from the Vina score, so the two are never
conflated.

### Validated acceptance, and why it is necessary

The scan optimises a proxy against two *frozen* ligand poses, and that proxy
is gameable in two distinct ways, both observed in practice:

1. **Carving to fit one pose.** A mutation that opens the pocket improves
   contact with the frozen pose while making the real, re-docked complex
   worse, because the ligand simply re-poses and buries less surface.
2. **Walling off the counter-ligand.** With the 6PPD pose frozen, growing a
   tryptophan into it scored **+30 kcal/mol of "selectivity"** for a steric
   clash a flexible ligand would avoid by moving. The first run duly proposed
   exactly that, and the blind re-dock showed 6PPD-quinone affinity had
   collapsed while 6PPD was now the *preferred* ligand.

The fixes, in `ppdq/design.py` and `scripts/04_design.py`:

* the discrimination term is clamped (`DISCRIMINATION_CAP`), so no single
  side chain can earn unbounded credit from a frozen-pose clash;
* a charge-burial desolvation penalty was added after the first run proposed
  burying two carboxylates (I41D, L97E) in a lipid calyx — free, as far as
  Vina is concerned, because it has no desolvation term;
* `_count_hbonds` counts **donors only**. It previously counted the side
  chain's own acceptors too, which scored a glutamate carboxylate sitting
  3 Å from a carbonyl oxygen as a favourable contact when two acceptors in
  contact actually repel;
* and every candidate mutation is now accepted **only if blind re-docking of
  both ligands improves the measured objective**.

The outcome: 3 of 10 proposals survived on 1RBP, 1 of 11 on 4IAW. Most of
what a frozen-pose scan proposes is an artefact of the frozen pose.

## Stages 7 and 8: making the result auditable

**Stage 7 (`07_rebuild_structure.py`)** regenerates a designed structure from
its own report, using the recorded rotamer indices, and verifies the rebuilt
sequence against the sequence the report claims. This is a provenance check,
and it is also how a bug was caught: `apply_mutations` was swapping the side
chain while leaving the **backbone labelled with the wild-type residue
name**, producing a chimeric residue (backbone ALA, side chain TRP). Every
PDB parser collapses that back to alanine with stray extra atoms, so the
written structure silently contained no mutations at all. Two regression
tests now pin it.

**Stage 8 (`08_evaluate.py`)** is the authoritative measurement, and exists
because stage 4's internal numbers are not comparable: they came from runs
with different random seeds and different conformer ensembles. It docks both
ligands into both structures with identical ensembles, settings and seeds,
and repeats the whole thing over independently generated ensembles.

The estimator matters. Docking is a **minimisation**, so a search that fails
to find the best pose reports a score that is too high, never too low. Across
repeated stochastic searches the *minimum* is the estimate of the attainable
optimum, and the seed-to-seed spread measures **search reliability** rather
than physical uncertainty. Taking the mean instead conflates the two: the
1RBP design looked rock-solid at ±0.00 under one ensemble, then showed ±0.71
under another — not because the protein changed, but because the search
intermittently missed a now-narrower basin. By the minimum, the affinity gain
reproduces across both ensembles (−0.34, −0.31); the selectivity gain does
not, and is reported as unproven.

## Stage 9: the reference binary

The in-repo engine reimplements a *published* method, and reimplementing is
not validating. Stage 9 closes that gap in two parts.

**Scoring.** Every pose is re-scored by the official AutoDock Vina v1.2.7
binary with `--score_only`. Final agreement: **Pearson r = 1.0000, mean
absolute difference 0.002 kcal/mol** over 20 poses — the residual is PDBQT
coordinate rounding. Getting there required fixing a typing bug that four
internal checks had missed: Vina treats a carbon bonded to **any
heteroatom** as polar, and sulfur is a heteroatom, so methionine CG/CE and
cysteine CB are polar rather than hydrophobic. Before the fix the mean
difference was 0.069 kcal/mol (max 0.288), concentrated entirely in the
methionine-lined 1RBP pocket; pockets without a methionine in contact
already agreed to ~0.000, which is what localised the fault.

That bug was not cosmetic. Fixing it raised crystal-pose recovery from 3/4
to **4/4** (the quinone case from 2.52 Å to 1.59 Å) and **inverted the
scaffold comparison**: beforehand the workflow over-rewarded the
methionine-rich 1RBP calyx and found almost no design gain anywhere, while
afterwards the 4IAW redesign emerged as the one real success.

**Search.** Real Vina also re-docks both ligands into both structures from
scratch. On identical structures its absolute scores run ~0.9 kcal/mol
better than the in-repo engine's. Since the two scoring functions now agree
to 0.002 kcal/mol, that difference is **entirely search**: a torsion-tree
search beats docking a fixed conformer ensemble as rigid bodies, and the gap
is widest in the large, open 4IAW pocket where ligand flexibility matters
most. This is why the design conclusion is taken from Vina rather than from
the in-repo engine, and why — with the binary available — Vina is the better
production choice. The in-repo implementation remains the dependency-free
fallback and supplies the per-side-chain energy decomposition the design
scan needs, which the Vina CLI does not expose.

## What this workflow does not do

Stated plainly, because these bound how far the output can be trusted:

* **Rigid backbone.** No relaxation after mutation, so strain introduced by a
  bulky substitution is only seen as clash, never relieved.
* **No solvation or entropy.** The function has no desolvation penalty and no
  configurational entropy, so **absolute affinities are not predicted** —
  candidates are ranked, not quantified. Vina units are not Kd.
* **Circularity.** Mutations are chosen with the same function used to score
  them. The blind re-dock and the 6PPD counter-screen reduce this but do not
  remove it. Independent rescoring (Rosetta, FEP, MM-GBSA) is the proper
  next step.
* **No design/dock cycling.** The scan runs against a single ligand pose from
  the wild type. Re-docking after each accepted mutation and then
  *re-scanning* against the updated pose — iterating design and docking to
  convergence — is the obvious methodological improvement and is not
  implemented here.
* **The in-repo search is weaker than the reference.** It finds poses ~0.9
  kcal/mol worse than Vina's on identical structures, worst in large open
  pockets. Use `tools/vina` for production numbers; stage 9 does.
* **Hydrogen bonds by distance only**, with no angular criterion.
* **No prediction of expression, folding, stability or aggregation.** The
  designed sequence is a hypothesis for the bench, which is what
  `docs/05-validation-plan.md` is for.
