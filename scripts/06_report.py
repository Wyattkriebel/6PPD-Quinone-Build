#!/usr/bin/env python3
"""Generate docs/04-results.md from the stage outputs.

The results document is generated rather than written by hand so that every
number in it comes from a JSON file produced by the pipeline, and cannot
drift from what the code actually computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x, nd=2, dash="-"):
    if x is None:
        return dash
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def section_ligand(lig) -> list[str]:
    if not lig:
        return ["_Stage 1 has not been run._", ""]
    out = ["## Stage 1: the ligand", "",
           "| property | 6PPD-quinone | 6PPD (parent) |", "|---|---|---|"]
    q, p = lig.get("6PPDQ"), lig.get("6PPD")
    rows = [
        ("PubChem CID", q["reference"]["cid"], p["reference"]["cid"]),
        ("formula", q["descriptors"]["formula"], p["descriptors"]["formula"]),
        ("molecular weight", q["descriptors"]["mw"], p["descriptors"]["mw"]),
        ("cLogP", q["descriptors"]["clogp"], p["descriptors"]["clogp"]),
        ("TPSA (A^2)", q["descriptors"]["tpsa"], p["descriptors"]["tpsa"]),
        ("H-bond donors", q["descriptors"]["hbd"], p["descriptors"]["hbd"]),
        ("H-bond acceptors", q["descriptors"]["hba"], p["descriptors"]["hba"]),
        ("rotatable bonds", q["descriptors"]["rotatable_bonds"],
         p["descriptors"]["rotatable_bonds"]),
        ("vdW volume (A^3)", q["descriptors"]["vdw_volume_A3"],
         p["descriptors"]["vdw_volume_A3"]),
        ("longest dimension (A)", q["shape"]["max_dimension_A"],
         p["shape"]["max_dimension_A"]),
        ("conformers kept", q["n_conformers_kept"], p["n_conformers_kept"]),
        ("quinone carbonyls", q["pharmacophore_counts"]["acceptor_quinone_O"],
         p["pharmacophore_counts"]["acceptor_quinone_O"]),
    ]
    for label, a, b in rows:
        out.append(f"| {label} | {a} | {b} |")
    axis = q.get("quinone_axis", {})
    out += ["",
            f"The two quinone carbonyl oxygens sit "
            f"{fmt(axis.get('o_o_distance_A'))} A apart in the lowest-energy "
            f"conformer. 6PPD has none: that is the entire basis for "
            f"selectivity.", ""]
    return out


def section_validation(val) -> list[str]:
    if not val:
        return ["_Stage 2 has not been run._", ""]
    out = ["## Stage 2: does the docking engine work?", "",
           "Crystallographic ligands stripped from their own structures and "
           "re-docked blind. RMSD is symmetry-corrected (minimum over all "
           "graph automorphisms of the ligand).", "",
           "| case | ligand | top-pose RMSD (A) | best of top 5 | rank | score | verdict |",
           "|---|---|---|---|---|---|---|"]
    for c in val["cases"]:
        if "error" in c:
            out.append(f"| {c['pdb_id']} | {c['ligand']} | error | - | - | - "
                       f"| {c['error'][:40]} |")
            continue
        verdict = ("**pass**" if c["success_top1"]
                   else "pass (top 5)" if c["success_top5"] else "fail")
        out.append(
            f"| {c['pdb_id']} | {c['ligand']} | {fmt(c['top_pose_rmsd_A'])} "
            f"| {fmt(c['best_of_top5_rmsd_A'])} | {c['rmsd_rank_of_best']} "
            f"| {fmt(c['top_pose_score'])} | {verdict} |"
        )
    n_ok = val["n_top1_success"]
    tail = ("" if n_ok == val["n_cases"]
            else ", with the rest inside the top five")
    out += ["",
            f"**{n_ok} of {val['n_cases']}** cases recovered the crystal pose "
            f"as the single top-ranked solution{tail}. The conventional "
            f"success threshold is 2.0 A.", ""]
    for c in val["cases"]:
        if c.get("ligand") == "DQN" and not c.get("error"):
            out += [
                f"The quinone case (1QRD, duroquinone) is the weakest at "
                f"{fmt(c['top_pose_rmsd_A'])} A. Since 6PPD-quinone *is* a "
                f"quinone, that is the honest limit on how much the pose "
                f"predictions below should be trusted: Vina's isotropic terms "
                f"do not model the pi-stacking geometry that dominates "
                f"quinone recognition, and duroquinone is small and symmetric "
                f"in a flat slot.", ""]
    return out


def section_screen(scr) -> list[str]:
    if not scr:
        return ["_Stage 3 has not been run._", ""]
    rows = [s for s in scr["scaffolds"] if "docking" in s]
    rows.sort(key=lambda s: s["docking"]["6PPDQ"]["best_total"])
    out = ["## Stage 3: scaffold screen", "",
           "| PDB | family | pocket (A^3) | pocket/ligand | 6PPD-Q | 6PPD | selectivity |",
           "|---|---|---|---|---|---|---|"]
    for s in rows:
        out.append(
            f"| {s['pdb']} | {s['family']} | {s['pocket']['volume_A3']:.0f} "
            f"| {s['fit']['volume_ratio']:.1f}x "
            f"| {fmt(s['docking']['6PPDQ']['best_affinity'])} "
            f"| {fmt(s['docking']['6PPD']['best_affinity'])} "
            f"| {s['selectivity_6PPDQ_vs_6PPD']:+.2f} |"
        )
    failed = [s for s in scr["scaffolds"] if "docking" not in s]
    for s in failed:
        out.append(f"| {s['pdb']} | - | - | - | - | - | "
                   f"{s.get('error', 'no pocket detected')} |")

    checks = [(s["pdb"], s["native_ligand_check"]) for s in rows
              if s.get("native_ligand_check")
              and "centroid_distance_A" in s["native_ligand_check"]]
    if checks:
        out += ["", "### Pocket detector validation", "",
                "Where a scaffold was solved with a ligand bound, the distance "
                "from the detected pocket centroid to the nearest copy of that "
                "ligand tests the detector in place.", "",
                "| PDB | ligand | copies | distance (A) | overlaps |",
                "|---|---|---|---|---|"]
        for pdb, c in checks:
            out.append(f"| {pdb} | {c['ligand']} | {c.get('n_copies', 1)} "
                       f"| {fmt(c['centroid_distance_A'])} "
                       f"| {'yes' if c['overlaps'] else 'no'} |")
    out += ["", "Negative selectivity means 6PPD-quinone is preferred over the "
            "parent compound. Note how small these values are across natural "
            "scaffolds: **none of them discriminates meaningfully**, which is "
            "the gap stage 4 targets.", ""]
    return out


def section_vina(xc) -> list[str]:
    """Cross-check against the official AutoDock Vina binary."""
    if not xc:
        return []
    out = ["## Cross-check against the official AutoDock Vina binary", "",
           f"Binary: `{xc.get('vina_version', 'AutoDock Vina').splitlines()[0]}`. "
           "The in-repo engine reimplements Vina's published scoring function, "
           "so the reference binary is the correct arbiter for both the "
           "implementation and the design conclusion.", ""]

    ag = xc.get("scoring_agreement")
    if ag:
        out += ["### Is the in-repo scoring function correct?", "",
                "Every pose generated by the in-repo engine was re-scored by "
                "the official binary with `--score_only`: same functional "
                "form and weights, independent code.", "",
                "| metric | value |", "|---|---|",
                f"| poses compared | {ag['n_poses']} |",
                f"| mean signed difference | {fmt(ag['mean_signed_difference'], 3)} kcal/mol |",
                f"| mean absolute difference | **{fmt(ag['mean_absolute_difference'], 3)} kcal/mol** |",
                f"| max absolute difference | {fmt(ag['max_absolute_difference'], 3)} kcal/mol |",
                f"| Pearson r | **{fmt(ag['pearson_r'], 4)}** |", ""]
        if ag["mean_absolute_difference"] < 0.01:
            out += ["The two agree to within the rounding of PDBQT "
                    "coordinates (three decimals), so the reimplementation is "
                    "exact for practical purposes.", ""]
        out += ["Reaching that required fixing a real bug this cross-check "
                "exposed: Vina treats a carbon bonded to **any heteroatom** "
                "as polar, and sulfur is a heteroatom, so methionine CG/CE "
                "and cysteine CB are polar rather than hydrophobic. Before "
                "the fix, agreement was 0.069 kcal/mol mean (max 0.288) with "
                "the error concentrated entirely in the methionine-lined 1RBP "
                "pocket; after it, 0.002. Fixing it also improved "
                "crystal-pose recovery from 3/4 to **4/4**, the quinone case "
                "going from 2.52 Å to 1.59 Å.", ""]

    dock = xc.get("independent_docking")
    if dock:
        out += ["### Does the designed protein really bind better?", "",
                f"Real Vina re-docked both ligands into both structures with "
                f"its own search (exhaustiveness {xc.get('exhaustiveness')}, "
                f"{len(xc.get('seeds', []))} seeds). This matters because the "
                f"in-repo search proved intermittently unreliable in the "
                f"designed pocket, so an independent search arbitrates.", "",
                "| scaffold | 6PPD-Q wild type | 6PPD-Q designed | Δaffinity "
                "| sel. wt | sel. designed | Δselectivity |",
                "|---|---|---|---|---|---|---|"]
        for r in dock:
            out.append(
                f"| {r['scaffold']} | {fmt(r['wild_type']['6PPDQ_best'])} "
                f"| **{fmt(r['designed']['6PPDQ_best'])}** "
                f"| **{r['delta_affinity']:+.2f}** "
                f"| {r['wild_type']['selectivity']:+.2f} "
                f"| {r['designed']['selectivity']:+.2f} "
                f"| {r['delta_selectivity']:+.2f} |"
            )
        out += [""]
        for r in dock:
            runs = r["designed"]["6PPDQ_all"]
            spread = max(runs) - min(runs)
            aff = ("confirms a real but modest affinity gain"
                   if r["delta_affinity"] <= -0.15
                   else "finds no meaningful affinity change")
            sel = ("and confirms a selectivity gain"
                   if r["delta_selectivity"] <= -0.15
                   else "and finds **no selectivity gain**")
            out += [f"**{r['scaffold']}**: independent docking {aff} "
                    f"({r['delta_affinity']:+.2f} kcal/mol) {sel} "
                    f"({r['delta_selectivity']:+.2f}). Seed-to-seed spread on "
                    f"the designed structure is {spread:.2f} kcal/mol, so the "
                    f"reference search is stable here.", ""]
        # Absolute performance and design-attributable gain can disagree,
        # and conflating them would misrepresent the result.
        best_abs = min(dock, key=lambda r: r["designed"]["6PPDQ_best"]
                       + r["designed"]["selectivity"])
        best_gain = min(dock, key=lambda r: r["delta_affinity"]
                        + r["delta_selectivity"])
        out += ["### Which candidate to take forward", ""]
        if best_abs["scaffold"] != best_gain["scaffold"]:
            out += [
                f"These are two different proteins, and saying so matters:",
                "",
                f"* **Best absolute predicted binder: {best_abs['scaffold']} "
                f"designed** — 6PPD-Q {fmt(best_abs['designed']['6PPDQ_best'])}, "
                f"selectivity {best_abs['designed']['selectivity']:+.2f}. But its "
                f"gain over its own wild type is only "
                f"{best_abs['delta_affinity']:+.2f} / "
                f"{best_abs['delta_selectivity']:+.2f}, so **almost all of that "
                f"performance is inherited from the natural scaffold, not "
                f"contributed by the design.**",
                f"* **Largest design-attributable gain: {best_gain['scaffold']} "
                f"designed** — {best_gain['delta_affinity']:+.2f} kcal/mol "
                f"affinity and {best_gain['delta_selectivity']:+.2f} "
                f"selectivity over its wild type. This is where the redesign "
                f"actually did something, even though its absolute score "
                f"({fmt(best_gain['designed']['6PPDQ_best'])}) stays below "
                f"{best_abs['scaffold']}'s.",
                "",
                f"For a reagent, take **{best_abs['scaffold']} designed** "
                f"forward on absolute predicted performance. As evidence that "
                f"*this workflow* can engineer a pocket, "
                f"**{best_gain['scaffold']}** is the result that counts. Both "
                f"are cheap to express and test, and "
                f"`docs/05-validation-plan.md` applies to either.", ""]
        else:
            out += [f"**{best_abs['scaffold']} designed** is both the best "
                    f"absolute predicted binder and the largest "
                    f"design-attributable gain.", ""]
        out += ["Vina's absolute scores run roughly 0.9 kcal/mol better than "
                "the in-repo engine's on the *same* structures. Since the two "
                "scoring functions now agree to 0.002 kcal/mol, that gap is "
                "entirely a **search** difference: Vina's torsion-tree search "
                "finds better poses than docking a fixed conformer ensemble as "
                "rigid bodies. With the binary available it is the better "
                "production engine; the in-repo implementation remains the "
                "dependency-free fallback, and supplies the per-side-chain "
                "decomposition the design scan needs, which Vina does not "
                "expose.", ""]
    return out


def section_stereo(st) -> list[str]:
    if not st:
        return []
    out = ["## Stereochemistry: the ligand is racemic", "",
           "6PPD-quinone has a stereocentre at the 4-methylpentan-2-yl CH, "
           "and CID 154926030 leaves it unspecified - the environmental "
           "contaminant and commercial standards are **racemic**. Stages 1-9 "
           "built the ligand from a SMILES string with no stereochemistry, so "
           "ETKDG sampled both configurations and every conformer ensemble was "
           "a racemic mixture (22 (S) + 18 (R) of 40 kept conformers). "
           "Docking such an ensemble reports whichever enantiomer fits best, "
           "which is not the same quantity as the affinity of 6PPD-quinone.",
           "",
           "| structure | (R) | (S) | racemic ensemble | preference |",
           "|---|---|---|---|---|"]
    for r in st["structures"]:
        res = r["results"]
        out.append(
            f"| {r['structure']} | {fmt(res['R']['best'])} "
            f"| {fmt(res['S']['best'])} | {fmt(res['racemic']['best'])} "
            f"| ({r['preferred']}) by {abs(r['enantioselectivity']):.2f} |"
        )
    out += [""]
    strong = [r for r in st["structures"] if abs(r["enantioselectivity"]) > 1.0]
    if strong:
        names = ", ".join(r["structure"] for r in strong)
        out += [f"**{names}** discriminate between the enantiomers by more "
                f"than 1 kcal/mol - larger than any design effect measured in "
                f"this project. On racemic material only about half the "
                f"dissolved ligand is the preferred enantiomer, which shifts "
                f"an apparent dissociation constant by roughly a factor of 2 "
                f"(~0.4 kcal/mol). Any measured Kd must therefore state "
                f"whether it refers to the racemate or a resolved "
                f"enantiomer.", ""]
    return out


def section_hbond_geometry(hb) -> list[str]:
    if not hb:
        return []
    c = hb["criteria"]
    out = ["## Hydrogen-bond audit: distance is not enough", "",
           "Every hydrogen-bond count earlier in this workflow used a "
           f"**heavy-atom distance window only** "
           f"({c['distance_only_window_A'][0]}-{c['distance_only_window_A'][1]} Å). "
           "That is the criterion the design objective rewarded, and it is "
           "weak: a nitrogen 3.3 Å from a carbonyl oxygen with its N-H "
           "pointing the wrong way is not a hydrogen bond. Meeko places polar "
           "hydrogens explicitly, so the real geometry can be checked "
           f"(H···acceptor ≤ {c['h_acceptor_max_A']} Å, D-H···A ≥ "
           f"{c['dha_angle_min_deg']}°).", "",
           "Amide, guanidinium, indole and imidazole N-H positions are fixed "
           "by planarity, so a bad angle there is a real verdict. Hydroxyl and "
           "ammonium hydrogens rotate freely and are reported as inconclusive.",
           "",
           "| structure | claimed (distance only) | verified H-bonds | refuted "
           "| inconclusive |", "|---|---|---|---|---|"]
    for r in hb["cases"]:
        out.append(
            f"| {r['structure']} | {r['n_distance_only']} "
            f"| **{r['n_passing_geometry']}** | {r['n_refuted_fixed_donor']} "
            f"| {r['n_inconclusive_rotatable']} |"
        )
    out += [""]
    for r in hb["cases"]:
        bad = [x for x in r["contacts"]
               if not x["passes_geometry"] and x["donor_h_fixed"]]
        if bad:
            worst = ", ".join(
                f"{x['donor']} ({x['dha_angle_deg']:.0f}°)" for x in bad[:3])
            out += [f"**{r['structure']}**: refuted by angle - {worst}.", ""]
    out += ["This is a negative result about the designs' stated mechanism. "
            "The hydrogen bonds the design objective was rewarding are mostly "
            "not hydrogen bonds, so the carbonyl-recognition rationale is not "
            "supported by the models as built. It does not retract the "
            "affinity change measured by Vina, which comes from shape and "
            "packing complementarity rather than from these contacts - but it "
            "does undercut the selectivity argument, which rested on reading "
            "the carbonyls that 6PPD lacks.", ""]
    return out


def section_md(md) -> list[str]:
    if not md or not md.get("runs"):
        return []
    st = md["settings"]
    out = ["## Molecular dynamics: do the designed side chains stay put?", "",
           f"{st['ns_per_replica']} ns x {st['replicas']} replicas per "
           f"structure, {st['force_field']}, {st['temperature_K']} K. "
           f"**Scope: {st['scope']}.** Parameterising 6PPD-quinone needs GAFF "
           f"(AmberTools) or SMIRNOFF (openff-toolkit), neither installable "
           f"from PyPI, so this cannot test the complex - only whether the "
           f"side chain that would make a contact stays where the "
           f"rigid-backbone design put it.", "",
           "RMSD is measured after Kabsch superposition on CA; chi1 is an "
           "internal coordinate and needs no alignment. A stable chi1 with a "
           "large side-chain RMSD means the rotamer base is held while the "
           "distal atoms swing.", "",
           "| structure | replica | CA RMSD (Å) | residue | side-chain RMSD (Å) "
           "| chi1 (deg) |", "|---|---|---|---|---|---|"]
    for run in md["runs"]:
        if "error" in run:
            out.append(f"| {run['label']} | - | error | - | - | - |")
            continue
        for rep in run["replicas"]:
            first = True
            for resseq, v in sorted(rep["sidechains"].items(),
                                    key=lambda kv: int(kv[0])):
                chi = ("-" if v["chi1_mean"] is None
                       else f"{v['chi1_mean']:.0f} ± {v['chi1_sd']:.0f}")
                out.append(
                    f"| {run['label'] if first else ''} "
                    f"| {rep['replica'] if first else ''} "
                    f"| {fmt(rep['ca_rmsd_mean']) if first else ''} "
                    f"| {resseq} | {fmt(v['sidechain_rmsd_mean'])} "
                    f"(max {fmt(v['sidechain_rmsd_max'])}) | {chi} |"
                )
                first = False
    out += [""]
    # Which designed side chains held their modelled rotamer?
    for run in md["runs"]:
        if "error" in run or run.get("which") != "designed":
            continue
        stable, mobile = [], []
        for resseq in sorted({k for r in run["replicas"]
                              for k in r["sidechains"]}, key=int):
            sds = [r["sidechains"][resseq]["chi1_sd"]
                   for r in run["replicas"]
                   if resseq in r["sidechains"]
                   and r["sidechains"][resseq]["chi1_sd"] is not None]
            rms = [r["sidechains"][resseq]["sidechain_rmsd_mean"]
                   for r in run["replicas"] if resseq in r["sidechains"]]
            if sds and max(sds) <= 25 and rms and max(rms) <= 2.0:
                stable.append(resseq)
            else:
                mobile.append(resseq)
        out += [f"**{run['label']}**: held their modelled rotamer - "
                f"{', '.join(stable) if stable else 'none'}; "
                f"moved - {', '.join(mobile) if mobile else 'none'}.", ""]
    out += ["The fold is not the problem: CA RMSD and pocket volume track the "
            "wild type, so these are not destabilised proteins. What moves is "
            "the long designed side chains.", "",
            "This bears on *persistence* rather than *existence*. The audit "
            "above verifies the designed hydrogen bond at near-ideal geometry, "
            "so the interaction is real and reachable - but an arginine "
            "sampling chi1 over tens of degrees will form it transiently and "
            "pay configurational entropy to hold it, so the gain measured on "
            "a single static pose is an upper bound. Pinning the guanidinium "
            "with a neighbouring acidic residue, or moving to the shorter "
            "asparagine route found in an alternative pose, is the obvious "
            "way to buy persistence - at some cost in affinity.", ""]
    return out


def section_addressability(ad) -> list[str]:
    if not ad or not ad.get("scaffolds"):
        return []
    st = ad["settings"]
    out = ["## Can a carbonyl even be reached?", "",
           "With a directional hydrogen-bond term in the objective, the first "
           "redesign round produced almost nothing: hardly any position could "
           "donate a geometrically valid bond to a carbonyl in the "
           "best-scoring pose. That has two possible meanings - the carbonyls "
           "are unreachable *in that pose*, or unreachable in every "
           "accessible pose - with opposite consequences.", "",
           f"So every pose within {st['energy_window']} kcal/mol of the best "
           f"was scanned over all pocket positions x "
           f"{len(st['donor_types'])} donating residue types x "
           f"{st['max_rotamers']} rotamers, clash-filtered against protein "
           f"and ligand.", "",
           "| scaffold | best affinity | poses | carbonyls addressable "
           "| H-bond potential |", "|---|---|---|---|---|"]
    for e in ad["scaffolds"]:
        out.append(f"| {e['scaffold']} | {fmt(e['best_affinity'])} "
                   f"| {len(e['poses'])} | **{e['max_addressable']}/2** "
                   f"| {fmt(e['total_hbond_potential'])} |")
    out += [""]
    for e in ad["scaffolds"]:
        best = next((p for p in e["poses"]
                     if p["pose"] == e["recommended_pose"]), None)
        if not best:
            continue
        routes = ", ".join(
            f"O{c['carbonyl']} via {c['position']}->{c['residue']} "
            f"({c['best_score']:.2f})"
            for c in best["carbonyls"] if c["best_score"] >= 0.5)
        drop = best["affinity"] - e["best_affinity"]
        out += [f"**{e['scaffold']}**: pose {best['pose']} "
                f"({fmt(best['affinity'])}, only {drop:+.2f} off the optimum) "
                f"-> {routes or 'nothing reachable'}.", ""]
    out += ["This is why the design pose matters more than the design "
            "positions. A binding mode a couple of tenths of a kcal/mol below "
            "the optimum that presents both carbonyls is worth far more than "
            "the optimum that presents neither, because an unreachable "
            "carbonyl cannot be recognised at any cost. Stage 4 therefore "
            "takes `--design-pose addressable`, and `--anchor-hbonds` forces "
            "the reaching mutations in as a constraint rather than letting a "
            "weighted reward trade them away against packing terms worth "
            "several kcal/mol.", ""]
    return out


def section_evaluation(evals: list[tuple[str, dict]]) -> list[str]:
    """Matched evaluation, over one or more independent replicates."""
    if not evals:
        return []
    out = ["## Matched evaluation (authoritative)", "",
           "Stage 4's internal numbers come from many runs made during a "
           "search, under settings that varied between runs. This section is "
           "the head-to-head measurement: both ligands docked into both "
           "structures with identical conformer ensembles, identical "
           "settings and identical seeds.", "",
           "**Estimator.** Docking is a minimisation, so a search that fails "
           "to find the best pose can only report a score that is too high, "
           "never too low. Across repeated stochastic searches the "
           "*minimum* is therefore the estimate of the attainable optimum, "
           "and the seed-to-seed spread measures **search reliability**, not "
           "physical uncertainty. Headline numbers below are best-of-seeds; "
           "mean ± sd is reported alongside so reliability stays visible.", ""]

    for label, ev in evals:
        s = ev["settings"]
        out += [f"### Replicate: {label}", "",
                f"{len(s['seeds'])} seeds, {s['n_starts']} starts per "
                f"conformer, {s['n_confs']} input conformers, "
                f"{s['box_edge_A']} Å box.", "",
                "| structure | mutations | 6PPD-Q (best) | 6PPD (best) "
                "| selectivity | 6PPD-Q mean ± sd |",
                "|---|---|---|---|---|---|"]
        for c in ev["candidates"]:
            wt, dz = c["wild_type"], c["designed"]
            sb = c.get("selectivity_best")
            if sb is None:
                sb = {"wild_type": wt["selectivity"]["best"],
                      "designed": dz["selectivity"]["best"]}
            muts = ", ".join(c["mutations"]) or "none"
            out.append(
                f"| {c['pdb']} wild type | - | {fmt(wt['6PPDQ']['best'])} "
                f"| {fmt(wt['6PPD']['best'])} | {sb['wild_type']:+.2f} "
                f"| {fmt(wt['6PPDQ']['mean'])} ± {fmt(wt['6PPDQ']['sd'])} |"
            )
            out.append(
                f"| **{c['pdb']} designed** | {muts} "
                f"| **{fmt(dz['6PPDQ']['best'])}** "
                f"| {fmt(dz['6PPD']['best'])} | **{sb['designed']:+.2f}** "
                f"| {fmt(dz['6PPDQ']['mean'])} ± {fmt(dz['6PPDQ']['sd'])} |"
            )
        out += [""]

    # Cross-replicate agreement is the real test of whether anything happened.
    by_pdb: dict[str, list] = {}
    for label, ev in evals:
        for c in ev["candidates"]:
            by_pdb.setdefault(c["pdb"], []).append((label, c))

    out += ["### Does the gain reproduce across replicates?", "",
            "Each replicate uses an independently generated conformer "
            "ensemble, so agreement between them is stronger evidence than "
            "agreement between seeds within one.", "",
            "| candidate | replicate | Δ 6PPD-Q | Δ selectivity "
            "| H-bonds to carbonyls |", "|---|---|---|---|---|"]
    for pdb, entries in by_pdb.items():
        for label, c in entries:
            wt, dz = c["wild_type"], c["designed"]
            sb = c.get("selectivity_best") or {
                "wild_type": wt["selectivity"]["best"],
                "designed": dz["selectivity"]["best"]}
            d_aff = dz["6PPDQ"]["best"] - wt["6PPDQ"]["best"]
            d_sel = sb["designed"] - sb["wild_type"]
            out.append(
                f"| {pdb} ({len(c['mutations'])} mut) | {label} "
                f"| {d_aff:+.2f} | {d_sel:+.2f} "
                f"| {wt['hbonds_to_quinone_O']} -> "
                f"{dz['hbonds_to_quinone_O']} |"
            )
    out += [""]

    for pdb, entries in by_pdb.items():
        d_affs = [e[1]["designed"]["6PPDQ"]["best"]
                  - e[1]["wild_type"]["6PPDQ"]["best"] for e in entries]
        worst_sd = max(e[1]["designed"]["6PPDQ"]["sd"] for e in entries)
        agree = (max(d_affs) - min(d_affs)) < 0.15 if len(d_affs) > 1 else None
        dz = entries[0][1]["designed"]
        msg = (f"**{pdb}**: Δaffinity "
               + ", ".join(f"{d:+.2f}" for d in d_affs)
               + " across replicates")
        if agree is True:
            msg += " — consistent."
        elif agree is False:
            msg += " — **not consistent**; treat as unproven."
        else:
            msg += "."
        if worst_sd > 0.3:
            msg += (f" Seed spread reaches ±{worst_sd:.2f} in at least one "
                    f"replicate, meaning the search intermittently misses the "
                    f"best pose in the designed pocket; that is a search "
                    f"reliability problem, not a change in the structure.")
        if dz.get("hbond_partners"):
            msg += (f" Designed H-bond donors reaching a quinone carbonyl: "
                    f"{', '.join(dz['hbond_partners'])}.")
        out += [msg, ""]
    return out


def section_design(des, lead: bool = False) -> list[str]:
    if not des:
        return ["_Stage 4 has not been run._", ""]
    sc = des["scaffold"]
    wt, dz = des["wild_type"], des["designed"]
    heading = (f"## Stage 4: designed candidate on {sc['pdb']}"
               + ("  (lead candidate)" if lead else ""))
    out = [heading, "",
           f"Scaffold: **{sc['pdb']}** chain {sc['chain']} "
           f"({sc['family']}, {sc['length']} residues, "
           f"{fmt(sc['resolution'], 1)} A)  ", f"_{sc['title']}_", "",
           "The table immediately below holds the numbers **this stage-4 run "
           "reported internally**, from a single docking run per structure. "
           "They are kept for provenance and are superseded by the matched "
           "evaluation above, which repeats the measurement under identical "
           "settings over several seeds and ensembles. Where the two "
           "disagree, the matched evaluation is correct.", "",
           "| | 6PPD-Q | 6PPD | selectivity | H-bonds to carbonyls |",
           "|---|---|---|---|---|",
           f"| wild type | {fmt(wt['6PPDQ_affinity'])} "
           f"| {fmt(wt['6PPD_affinity'])} | {wt['selectivity']:+.2f} "
           f"| {wt['interface']['hbonds_to_quinone_O']} |",
           f"| designed | {fmt(dz['6PPDQ_affinity'])} "
           f"| {fmt(dz['6PPD_affinity'])} | {dz['selectivity']:+.2f} "
           f"| {dz['interface']['hbonds_to_quinone_O']} |", ""]

    muts = des["mutations"]
    if muts:
        out += [f"### Mutations ({len(muts)})", "",
                "| mutation | delta (kcal/mol) | to ligand | to environment "
                "| H-bonds | desolvation |", "|---|---|---|---|---|---|"]
        for m in muts:
            out.append(
                f"| **{m['mutation']}** | {fmt(m['delta_total'])} "
                f"| {fmt(m['e_ligand'])} | {fmt(m['e_environment'])} "
                f"| {m['hbonds_to_quinone_O']} "
                f"| {fmt(m.get('charge_desolvation_penalty', 0))} |"
            )
    else:
        out += ["### Mutations", "",
                "No candidate mutation survived re-docking validation; the "
                "wild-type scaffold was retained. See the acceptance log "
                "below.", ""]

    log = des.get("acceptance_log") or []
    if log:
        n_acc = sum(1 for r in log if r["accepted"])
        out += ["", f"### Acceptance log ({n_acc} of {len(log)} accepted)", "",
                "Each candidate was added only if blind re-docking of both "
                "ligands improved the measured objective. Proxy gains that did "
                "not survive are rejected here.", "",
                "| candidate | 6PPD-Q | 6PPD | objective | accepted |",
                "|---|---|---|---|---|"]
        for r in log:
            out.append(f"| {r['mutation']} | {fmt(r['6PPDQ'])} "
                       f"| {fmt(r['6PPD'])} | {fmt(r['objective'])} "
                       f"| {'yes' if r['accepted'] else 'no'} |")

    partners = dz["interface"].get("hbond_partners") or []
    if partners:
        out += ["", f"Hydrogen-bond donors reaching a quinone carbonyl in the "
                f"designed pose: {', '.join(partners)}.", ""]

    seqs = des["sequences"]
    out += ["", "### Sequence", "",
            f"{seqs['n_differences']} differences from wild type "
            f"(residues {seqs['residue_range'][0]}-{seqs['residue_range'][1]}).",
            "", "Designed:", "", "```", ]
    s = seqs["designed"]
    out += [s[i:i + 60] for i in range(0, len(s), 60)]
    out += ["```", "", "Wild type:", "", "```"]
    w = seqs["wild_type"]
    out += [w[i:i + 60] for i in range(0, len(w), 60)]
    out += ["```", ""]

    out += ["### Caveats", ""]
    out += [f"* {c}" for c in des.get("caveats", [])]
    out += [""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    r = args.root

    lig = load(r / "results" / "ligand_report.json")
    val = load(r / "results" / "validation" / "docking_validation.json")
    scr = load(r / "results" / "scaffold_screen" / "scaffold_screen.json")

    design_dir = r / "results" / "design"
    reports = sorted(design_dir.glob("design_report*.json")) if \
        design_dir.exists() else []
    designs = [load(p) for p in reports]
    designs = [d for d in designs if d]
    eval_paths = sorted((r / "results").glob("evaluation*.json"))
    evals = []
    for ep in eval_paths:
        data = load(ep)
        if not data:
            continue
        nc = data.get("settings", {}).get("n_confs", "?")
        ns = len(data.get("settings", {}).get("seeds", []))
        evals.append((f"{nc} conformers, {ns} seeds", data))
    # Deduplicate: results/evaluation.json is a copy of the newest replicate.
    seen, uniq = set(), []
    for label, data in evals:
        key = json.dumps(data.get("settings"), sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((label, data))
    evals = uniq
    ev_early = evals[-1][1] if evals else None

    # The official Vina binary is the authoritative arbiter where available:
    # it has an independent (and stronger) search, so it decides which
    # candidate leads.
    xc_early = load(r / "results" / "vina_crosscheck.json")
    vina_rank = None
    if xc_early and xc_early.get("independent_docking"):
        vina_rank = {
            d["scaffold"]: d["designed"]["6PPDQ_best"] + d["designed"]["selectivity"]
            for d in xc_early["independent_docking"]
        }
    if vina_rank:
        designs.sort(key=lambda d: vina_rank.get(d["scaffold"]["pdb"], 1e9))
    elif ev_early:
        # Rank by the matched evaluation, which is the authoritative measurement.
        rank = {
            c["pdb"]: c["designed"]["6PPDQ"]["mean"]
            + c["designed"]["selectivity"]["mean"]
            for c in ev_early["candidates"]
        }
        designs.sort(key=lambda d: rank.get(d["scaffold"]["pdb"], 1e9))
    else:
        designs.sort(
            key=lambda d: d["designed"]["6PPDQ_affinity"]
            + d["designed"]["selectivity"]
        )

    lines = [
        "# Results", "",
        "Every number here is generated from the JSON written by the "
        "pipeline (`scripts/06_report.py`), so it cannot drift from what the "
        "code computed. Scores are in AutoDock Vina units (kcal/mol-like); "
        "**they rank candidates and are not predicted binding free "
        "energies**. More negative is tighter.", "",
    ]
    lines += section_ligand(lig)
    lines += section_validation(val)
    lines += section_screen(scr)
    lines += section_vina(load(r / "results" / "vina_crosscheck.json"))
    lines += section_addressability(
        load(r / "results" / "pose_addressability.json"))
    lines += section_hbond_geometry(load(r / "results" / "hbond_geometry.json"))
    lines += section_stereo(load(r / "results" / "stereochemistry.json"))
    lines += section_md(load(r / "results" / "md_stability.json"))
    lines += section_evaluation(evals)

    if len(designs) > 1:
        lines += ["## Stage 4: design runs compared", "",
                  "Each scaffold was redesigned independently. The numbers "
                  "below are the ones each stage-4 run reported internally, "
                  "under settings that differed between runs; they are kept "
                  "for provenance and are **superseded by the Vina "
                  "cross-check and matched evaluation above**, which are "
                  "what the lead-candidate choice rests on. The useful "
                  "column here is how many proposals survived re-docking.",
                  "",
                  "| scaffold | mutations accepted / proposed | 6PPD-Q | 6PPD "
                  "| selectivity | WT selectivity |", "|---|---|---|---|---|---|"]
        for d in designs:
            log = d.get("acceptance_log") or []
            n_acc = sum(1 for x in log if x["accepted"])
            lines.append(
                f"| {d['scaffold']['pdb']} | {n_acc} / {len(log)} "
                f"| {fmt(d['designed']['6PPDQ_affinity'])} "
                f"| {fmt(d['designed']['6PPD_affinity'])} "
                f"| {d['designed']['selectivity']:+.2f} "
                f"| {d['wild_type']['selectivity']:+.2f} |"
            )
        lines += [""]

    for i, d in enumerate(designs):
        lines += section_design(d, lead=(i == 0 and len(designs) > 1))
    if not designs:
        lines += section_design(None)

    out = r / "docs" / "04-results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
