# Choosing a scaffold

## Why reprogram a natural scaffold at all

Two routes lead to a small-molecule binding protein:

1. **Template-based** — take a protein that already has a pocket of roughly
   the right size and shape, and redesign its lining.
2. **De novo** — generate a backbone around the ligand with a diffusion
   model, then design a sequence for it.

Route 2 is more powerful and is now well precedented for small molecules
(RFdiffusion-AA plus LigandMPNN), but it needs a GPU, large model weights,
and typically thousands of designs filtered down to a handful worth testing.
Route 1 runs on a laptop, produces a candidate whose fold is already known to
be stable and expressible, and — crucially — produces a **testable hypothesis
with a wild-type control built in**. This repository takes route 1 as the
main line and leaves route 2 wired up as the optional stage 5.

## Why the lipocalin fold

The scaffold panel is dominated by lipocalins, for reasons specific to this
ligand:

* **The right shape.** 6PPD-quinone is a flat, elongated slot-filler:
  ~12.8 Å long, 4.8 × 4.0 Å in cross-section, 292 Å³. The lipocalin fold is
  an eight-stranded antiparallel β-barrel enclosing a single deep **calyx**,
  which is exactly a hydrophobic slot rather than a spherical cavity. Most
  globular enzymes offer either a shallow surface groove or a small buried
  cavity; neither fits.
* **Natural promiscuity.** Lipocalins evolved to carry assorted small
  hydrophobic cargo — retinol, fatty acids, pheromones, bilins, siderophores.
  The binding site is not catalytically constrained, so changing it does not
  break a mechanism.
* **A real engineering precedent.** The **Anticalin** platform reprograms
  this calyx to bind non-natural small molecules, with reported successes
  against digoxigenin, fluorescein and metal chelates. The panel includes
  **4IAW**, an engineered human lipocalin-2 bound to a Y-DTPA chelate — i.e.
  direct structural evidence that this calyx can be redirected to a ligand
  it never evolved for.
* **Practical protein.** ~160–180 residues, monomeric, no cofactor required,
  and well established in bacterial expression.

Fatty-acid-binding proteins (FABPs) were included as a related β-barrel
calyx, and **NQO1** as the natural quinone-binding comparison.

## Why not NQO1, the obvious choice

NQO1 is the protein that actually binds quinones in human biology, and
duroquinone's complex with it (1QRD) is one of this workflow's validation
cases. It is still the wrong scaffold here:

* It is an **enzyme**, and it *reduces* quinones using FAD. A sensing or
  sequestration reagent that chemically consumes its analyte is
  self-defeating.
* Its quinone site is a flat slot sandwiched against the FAD isoalloxazine
  ring, so the cofactor is structurally load-bearing — any binder built on it
  inherits a dependency on bound FAD.
* The screen bears this out: the detected pocket is small (92 Å³, 0.3× the
  ligand) and the docking score is mediocre.

It is a useful reference point for what quinone recognition looks like, not
a chassis.

## What the screen found

Full table in `docs/04-results.md`. The two findings that shaped stage 4:

**1. Affinity is easy; selectivity is not.** Several scaffolds dock
6PPD-quinone respectably (1RBP −8.8, 1ADL −7.9, 1BBP −7.8 Vina units). But
the selectivity column — the score difference against the parent compound
6PPD — is near zero almost everywhere, and in several cases the *parent*
is preferred. That is expected: 6PPD and 6PPD-quinone are nearly the same
size and shape, and 6PPD is actually *more* lipophilic (cLogP 5.3 vs 3.0).
A hydrophobic calyx selects for the wrong one.

So the design objective cannot be "bind 6PPD-quinone tightly". It has to be
"bind 6PPD-quinone **in preference to** 6PPD", which means engineering
hydrogen-bond donors onto the two quinone carbonyls — the only feature the
parent lacks.

**2. The best-fitting pocket is not the most open one.** Pocket volume
across the panel spans 60–716 Å³. The scaffold with the largest cavity
(4IAW, 2.5× the ligand volume) does not give the best score, because a
cavity much larger than the ligand buries less surface per unit volume.
`choose_pocket` therefore ranks on enclosure and size *ratio*, not raw
volume.

## The scaffolds taken forward, and what happened

**Both** 1RBP and 4IAW were redesigned, and the outcome was not the one the
screen predicted.

**1RBP** — human serum retinol-binding protein (RBP4) — was the obvious
pick: best 6PPD-quinone docking score in the panel (−8.61), a calyx that is
a validated case for this engine (retinol re-docks into it at **0.38 Å**,
the best result in the validation suite), single chain, 175 residues, 2.0 Å
structure, human protein, and a pocket detector that independently finds the
retinol site to 0.48 Å.

It was also the **worst design substrate in the panel**, for exactly the
reason that made it score well: its calyx is already an excellent
hydrophobic slot for a molecule of this shape, so there is no headroom. Only
1 of 9 proposed mutations survived blind re-docking, and the reference Vina
binary puts that variant's gain over wild type at −0.05 kcal/mol — within
noise of nothing. Its strong absolute score (−9.78) is almost entirely
inherited from the natural protein.

**4IAW** — an engineered lipocalin-2 Anticalin — looked worse on the screen
(−6.91) but had two things 1RBP lacked: the panel's best wild-type
selectivity (−0.99) and a calyx 2.5× the ligand's volume, i.e. **room to
build into**. Four mutations survived validation there, and the reference
binary confirms −0.87 kcal/mol of affinity and −0.39 of selectivity over its
own wild type.

The generalisable lesson: **a screen ranked on wild-type affinity selects
against design potential.** The scaffold that already binds the ligand well
has nothing left to optimise; the roomier, weaker-binding one does. If this
workflow were rerun, the scaffold score would be combined with an explicit
headroom term — spare pocket volume and unsatisfied pharmacophore features —
rather than wild-type affinity alone.

Honest counterpoints that remain:

* RBP4 carries three disulfides and is a secreted serum protein, so
  periplasmic expression or a refolding protocol is likely needed. The same
  applies to lipocalin-2.
* 4IAW is already an engineered variant rather than a natural protein, so
  its parent (wild-type human LCN2, or 3S26 for the murine form) may be the
  cleaner chassis for a fresh round.
* RBP4's native ligand, retinol, is itself a long hydrophobic molecule, so
  the wild-type calyx suits 6PPD nearly as well as 6PPD-quinone — part of
  why its wild-type selectivity is poor and hard to engineer away.
