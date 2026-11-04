# Taking the candidate to the bench

The computational output is a ranked hypothesis. This is the shortest path to
finding out whether it is right, ordered so that the cheapest experiments
that can kill the design come first.

## Handling first

6PPD-quinone is acutely lethal to coho salmon below 1 µg/L. Treat all stock
solutions and assay waste as hazardous aquatic toxicant: no drain disposal,
collect organic waste separately, and keep it out of any water stream. Order
it as an analytical standard — it is commercially available — rather than
synthesising it.

Its water solubility is very low (reported in the tens of µg/L, consistent
with the computed cLogP of ~3–4). **This constrains every assay below**: work
below the solubility limit with a carrier solvent (≤1% DMSO, matched in all
controls), and verify by LC-MS/MS that the nominal concentration is the
actual dissolved concentration. Apparent "no binding" results are often
really "the ligand precipitated".

## 1. Express and purify (1–2 weeks)

Synthesise the designed gene with *E. coli*-optimised codons and a C-terminal
His6 tag.

* Lipocalin-family scaffolds carry a structural disulfide, so periplasmic
  export (PelB or DsbA leader) in a strain such as BL21(DE3) or SHuffle
  generally beats cytoplasmic expression. If yield is poor, refolding from
  inclusion bodies is well precedented for this fold.
* Purify by IMAC then size-exclusion. **Check monodispersity by SEC** — a
  redesigned hydrophobic pocket is a plausible aggregation liability, and an
  oligomeric prep will produce meaningless binding data.
* Express the wild-type scaffold in parallel. It is the control that every
  subsequent number is interpreted against.

Kill criterion: no soluble monomeric protein → revisit the mutation set,
reducing the count or backing off the bulkiest substitutions.

## 2. Confirm it still folds (days)

* Circular dichroism for secondary-structure content against wild type.
* nanoDSF or thermal-shift for Tm. Pocket redesign commonly costs several °C;
  a loss of >10 °C suggests the mutations are destabilising the core rather
  than lining a cavity.

## 3. Detect binding (1–2 weeks)

Run at least two methods with different failure modes.

* **Thermal shift.** Fast and cheap. A quinone that binds a folded pocket
  usually shifts Tm measurably. Good first pass.
* **Intrinsic tryptophan fluorescence quenching.** The design is expected to
  place aromatics against the quinone, and quinones quench tryptophan
  efficiently, so this should be sensitive. 6PPD-quinone absorbs in the near
  UV–visible, so **correct for inner-filter effects** or the quench will be
  overestimated.
* **Microscale thermophoresis.** The method of choice for a poorly soluble
  small ligand against a labelled protein; needs little material and
  tolerates low concentrations.
* **ITC** only if solubility allows the concentrations it needs — for this
  ligand that is unlikely without unacceptable co-solvent.
* **SPR** with protein immobilised and ligand as analyte: at 298 Da the
  response is small, so it needs high surface density and careful
  solvent-correction.

Report Kd with the dissolved-concentration caveat, and state the co-solvent.

## 4. Test selectivity — the real question

A binder that cannot distinguish 6PPD-quinone from 6PPD is not useful.
Titrate, under identical conditions:

1. **6PPD** (the parent, PubChem CID 13101) — the critical counter-ligand.
   The design's whole selectivity rationale is the two quinone carbonyls
   that 6PPD lacks.
2. Other *p*-phenylenediamine antiozonants found alongside it (DPPD, IPPD,
   77PD) and their quinones.
3. Unrelated quinones (1,4-benzoquinone, duroquinone, menadione) to test
   whether the pocket reads the whole molecule or just the quinone head.
4. Catechols and simple aromatics as negative controls.

The meaningful figure of merit is the **selectivity ratio**
Kd(6PPD)/Kd(6PPD-Q), not the absolute Kd.

## 5. Confirm the binding mode (1–3 months)

Only worth doing once binding and selectivity hold up.

* Co-crystallography: this fold crystallises readily and small-molecule
  complexes are routine. Compare the observed pose to
  `results/design/*_designed_6PPDQ.sdf`. **A pose prediction that is wrong by
  more than ~2 Å means the design rationale was luck**, even if binding is
  real.
* Alternatively, NMR chemical-shift perturbation mapping to confirm the
  ligand occupies the intended calyx.
* Mutate the key designed contacts back, singly, and confirm affinity drops.
  If the predicted hydrogen-bond donors to the quinone carbonyls can be
  removed with no cost, the mechanism is not what the model claims.

## 6. Demonstrate the application

* Immobilise on resin and measure depletion of 6PPD-quinone from spiked
  water by LC-MS/MS, benchmarked against activated carbon. Activated carbon
  is cheap and works; a protein sorbent earns its place only through
  **selectivity** in a matrix full of competing organics, so run the
  comparison in real road runoff, not clean buffer.
* For sensing, convert binding to signal — a fluorophore conjugated at the
  calyx rim, or a split-reporter format — and establish the limit of
  detection against the sub-µg/L concentrations that matter ecologically.

## Expected failure modes, and the response

| what happens | likely cause | response |
|---|---|---|
| insoluble / aggregated | too many hydrophobic mutations | reduce mutation count; keep polar rim residues |
| folds, no binding | pose was wrong, or pocket too open | re-run design on the next-ranked scaffold; consider the de-novo track |
| binds both 6PPD-Q and 6PPD | shape-driven, not carbonyl-driven | raise `hbond_bonus`; require ≥2 H-bonds to the carbonyls |
| binds, but weakly (high µM) | expected for a first round | affinity maturation: randomise the designed positions and select by display |

A first-round computational design landing in the high-µM to µM range would
be a normal, publishable starting point, not a failure. Engineered
small-molecule binders on this fold reached nanomolar affinity through
directed-evolution rounds *after* a modest computational or library
starting point — the realistic role of this workflow is to supply that
starting point and the selectivity bias, not a finished reagent.
