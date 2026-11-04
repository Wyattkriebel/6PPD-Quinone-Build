#!/usr/bin/env python3
"""Stage 4: redesign the winning scaffold's pocket into a 6PPD-quinone binder.

Steps
-----
1. pick the best scaffold from the stage-3 screen (or ``--scaffold``)
2. dock 6PPD-quinone and keep the best pose
3. scan every pocket-lining position over the design alphabet x rotamers
4. accept mutations greedily with repacking passes
5. build the mutant, then *re-dock both ligands into it blind*

Step 5 matters: the designed side chains are chosen using the same scoring
function, so an improvement measured in place would be circular. Re-docking
from scratch at least confirms the intended pose is still the best one the
search can find, and the counter-screen against 6PPD tests selectivity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import design, dock, ligand, pocket, rotamers, scoring
from ppdq import pdbtools as pt


def quinone_oxygen_indices(mol: Chem.Mol) -> list[int]:
    """Heavy-atom indices of the two quinone carbonyl oxygens."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if heavy != list(range(len(heavy))):
        raise RuntimeError("heavy atoms are not the leading indices")
    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    return [m[0] for m in mol.GetSubstructMatches(patt)]


def prep_ligand(name: str, n_confs: int):
    mol = ligand.build(name)
    mol, records = ligand.generate_conformers(mol, n_confs=n_confs, max_keep=40)
    strain = {r["conf_id"]: r["relative_energy"] for r in records}
    return mol, strain


def dock_into(atoms, mol, strain, centre, edge, n_starts, seed=20261103):
    receptor = scoring.type_protein(atoms)
    box = dock.Box.cubic(centre, edge=edge)
    poses, _ = dock.dock(mol, receptor, box, conf_strain=strain,
                         n_starts=n_starts, seed=seed)
    top = dock.finalize(poses, mol, receptor, max_out=5)
    return receptor, top


def interface_metrics(pose_coords, lig_typed, atoms, quinone_o_coords) -> dict:
    """Pose-level descriptors that are not the objective being optimised."""
    rec = scoring.type_protein(atoms)
    from scipy.spatial import cKDTree
    tree = cKDTree(rec.coords)

    contacts = tree.query_ball_point(pose_coords, 4.5)
    n_contacts = sum(len(c) for c in contacts)
    buried = sum(1 for c in contacts if len(c) > 0)

    # Hydrogen bonds to the quinone carbonyls, by heavy-atom distance.
    don = rec.coords[rec.donor]
    hb = 0
    partners: list[str] = []
    if len(don) and len(quinone_o_coords):
        d = np.linalg.norm(don[:, None, :] - quinone_o_coords[None, :, :], axis=-1)
        hits = np.argwhere((d >= design.HBOND_MIN) & (d <= design.HBOND_MAX))
        hb = len(hits)
        don_idx = np.flatnonzero(rec.donor)
        for di, _ in hits:
            k = don_idx[di]
            partners.append(f"{atoms.res_names[k]}{atoms.res_seqs[k]}"
                            f":{atoms.atom_names[k]}")
    return {
        "n_contacts_within_4.5A": int(n_contacts),
        "ligand_atoms_in_contact": f"{buried}/{len(pose_coords)}",
        "hbonds_to_quinone_O": int(hb),
        "hbond_partners": sorted(set(partners)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--scaffold", help="PDB id to design on (default: screen winner)")
    ap.add_argument("--n-starts", type=int, default=28)
    ap.add_argument("--n-confs", type=int, default=250)
    ap.add_argument("--max-mutations", type=int, default=10)
    ap.add_argument("--hbond-bonus", type=float, default=0.5)
    ap.add_argument("--max-rotamers", type=int, default=25)
    ap.add_argument("--accept-starts", type=int, default=14,
                    help="docking starts used in the accept/reject loop")
    ap.add_argument("--selectivity-weight", type=float, default=1.0,
                    help="weight on discriminating 6PPD-quinone from 6PPD")
    args = ap.parse_args()

    screen_path = args.root / "results" / "scaffold_screen" / "scaffold_screen.json"
    screen = json.loads(screen_path.read_text())
    usable = [s for s in screen["scaffolds"] if "docking" in s]
    if not usable:
        raise SystemExit("no usable scaffolds in the stage-3 screen")

    if args.scaffold:
        chosen = next(s for s in usable
                      if s["pdb"].upper() == args.scaffold.upper())
    else:
        chosen = min(usable, key=lambda s: s["docking"]["6PPDQ"]["best_total"])

    print(f"designing on {chosen['pdb']} chain {chosen['chain']} "
          f"({chosen['family']})")
    print(f"  {chosen['title']}")
    print(f"  WT docking: 6PPD-Q {chosen['docking']['6PPDQ']['best_affinity']}, "
          f"6PPD {chosen['docking']['6PPD']['best_affinity']}, "
          f"selectivity {chosen['selectivity_6PPDQ_vs_6PPD']:+.2f}")

    clean = args.root / "data" / "scaffolds" / f"{chosen['pdb']}_{chosen['chain']}.pdb"
    atoms = pt.atom_array(clean)
    seq, nums = pt.sequence(clean, chosen["chain"])

    print("\npreparing ligands ...")
    qmol, qstrain = prep_ligand("6PPDQ", args.n_confs)
    pmol, pstrain = prep_ligand("6PPD", args.n_confs)
    o_idx = quinone_oxygen_indices(qmol)
    centre = np.array(chosen["pocket"]["centroid"], dtype=float)
    edge = max(20.0, chosen["fit"]["ligand_max_dim_A"] + 8.0)

    print("docking 6PPD-quinone into the wild-type pocket ...")
    wt_rec, wt_top = dock_into(atoms, qmol, qstrain, centre, edge, args.n_starts)
    wt_pose = wt_top[0]
    wt_q_o = wt_pose.coords[o_idx]
    print(f"  best WT pose: {wt_pose.affinity:.2f} "
          f"(strain {wt_pose.strain:.2f})")

    print("docking 6PPD into the wild-type pocket (counter-screen) ...")
    _, wt_p_top = dock_into(atoms, pmol, pstrain, centre, edge, args.n_starts)
    print(f"  best WT 6PPD pose: {wt_p_top[0].affinity:.2f}")

    # The 6PPD pose is fed into design so every candidate side chain is
    # scored on how well it discriminates, not just how well it binds.
    p_typed = scoring.type_ligand(pmol, conf_id=wt_p_top[0].conf_id)
    counter_typed = scoring.TypedAtoms(
        wt_p_top[0].coords, p_typed.radii, p_typed.hydrophobic,
        p_typed.donor, p_typed.acceptor,
    )

    lib = rotamers.RotamerLibrary.load(args.root / "data" / "rotamers.npz")
    lig_typed = scoring.type_ligand(qmol, conf_id=wt_pose.conf_id)
    lig_typed = scoring.TypedAtoms(
        wt_pose.coords, lig_typed.radii, lig_typed.hydrophobic,
        lig_typed.donor, lig_typed.acceptor,
    )

    positions = design.find_positions(atoms, wt_pose.coords)
    designable = [p for p in positions if p.wt not in design.PROTECTED_WT]
    print(f"\n{len(positions)} pocket-lining residues, "
          f"{len(designable)} designable "
          f"({', '.join(p.label for p in designable)})")

    print("\nscanning design alphabet x rotamers ...")
    muts, trace = design.design_pocket(
        atoms, lig_typed, wt_q_o, lib,
        positions=positions,
        hbond_bonus=args.hbond_bonus,
        max_mutations=args.max_mutations,
        max_rotamers=args.max_rotamers,
        counter=counter_typed,
        selectivity_weight=args.selectivity_weight,
        verbose=True,
    )
    if not muts:
        print("no mutation improved the objective; keeping wild type")

    print(f"\n{len(muts)} candidate mutations proposed: "
          f"{', '.join(m.name for m in muts) or '(none)'}")

    # ------------------------------------------------------------------
    # Validated greedy acceptance.
    #
    # The scan above optimises a proxy against two *frozen* ligand poses,
    # which is gameable: a mutation can score well by colliding with where
    # the 6PPD pose happens to sit, or by carving the pocket open to fit a
    # slightly imperfect 6PPD-quinone pose. Both were observed. So each
    # candidate is now added only if blind re-docking of both ligands
    # actually improves the measured objective.
    # ------------------------------------------------------------------
    def measured(atoms_in, label: str) -> tuple[float, float, float]:
        _, q_top = dock_into(atoms_in, qmol, qstrain, centre, edge,
                             args.accept_starts, seed=4242)
        _, p_top = dock_into(atoms_in, pmol, pstrain, centre, edge,
                             args.accept_starts, seed=4242)
        aq, ap = q_top[0].affinity, p_top[0].affinity
        sel = aq - ap
        obj = aq + args.selectivity_weight * sel
        print(f"      {label:24} 6PPD-Q {aq:6.2f}  6PPD {ap:6.2f}  "
              f"sel {sel:+5.2f}  objective {obj:6.2f}")
        return aq, ap, obj

    print("\nvalidating each candidate by blind re-docking ...")
    print("      (objective = affinity(6PPD-Q) + w x selectivity, lower better)")
    _, _, base_obj = measured(atoms, "wild type")
    kept: list = []
    accept_log: list[dict] = []
    for cand in muts:
        trial = kept + [cand]
        trial_atoms, _ = design.apply_mutations(atoms, trial, lib)
        aq, ap, obj = measured(trial_atoms, f"+{cand.name}")
        improved = obj < base_obj - 0.10
        accept_log.append({
            "mutation": cand.name, "objective": round(obj, 2),
            "previous_objective": round(base_obj, 2),
            "6PPDQ": round(aq, 2), "6PPD": round(ap, 2),
            "accepted": bool(improved),
        })
        if improved:
            kept = trial
            base_obj = obj
            print(f"        -> accepted ({cand.name})")
        else:
            print(f"        -> rejected ({cand.name}); "
                  f"proxy gain did not survive re-docking")

    muts = kept
    print(f"\naccepted {len(muts)} of {len(accept_log)} candidates: "
          f"{', '.join(m.name for m in muts) or '(none - wild type retained)'}")

    mutant_atoms, _ = design.apply_mutations(atoms, muts, lib)
    mutant_seq = design.mutate_sequence(seq, nums, muts)
    out_dir = args.root / "results" / "design"
    out_dir.mkdir(parents=True, exist_ok=True)
    design.write_pdb(
        mutant_atoms, out_dir / f"{chosen['pdb']}_designed.pdb",
        title=f"designed 6PPD-quinone binder from {chosen['pdb']}",
    )

    print("\nre-docking both ligands into the designed pocket (blind) ...")
    mut_rec, mut_top = dock_into(mutant_atoms, qmol, qstrain, centre, edge,
                                 args.n_starts)
    mut_pose = mut_top[0]
    _, mut_p_top = dock_into(mutant_atoms, pmol, pstrain, centre, edge,
                             args.n_starts)

    dock.write_poses(mut_top, qmol, out_dir / f"{chosen['pdb']}_designed_6PPDQ.sdf")
    dock.write_poses(wt_top, qmol, out_dir / f"{chosen['pdb']}_wt_6PPDQ.sdf")

    mut_q_o = mut_pose.coords[o_idx]
    wt_metrics = interface_metrics(wt_pose.coords, lig_typed, atoms, wt_q_o)
    mut_metrics = interface_metrics(mut_pose.coords, lig_typed, mutant_atoms,
                                    mut_q_o)

    wt_sel = wt_top[0].affinity - wt_p_top[0].affinity
    mut_sel = mut_pose.affinity - mut_p_top[0].affinity

    report = {
        "scaffold": {
            "pdb": chosen["pdb"], "chain": chosen["chain"],
            "title": chosen["title"], "family": chosen["family"],
            "resolution": chosen["resolution"], "length": chosen["length"],
        },
        "pocket": chosen["pocket"],
        "designable_positions": [p.label for p in designable],
        "mutations": [m.to_dict() for m in muts],
        "design_trace": trace,
        "acceptance_log": accept_log,
        "discrimination_cap": design.DISCRIMINATION_CAP,
        "hbond_bonus_used": args.hbond_bonus,
        "selectivity_weight_used": args.selectivity_weight,
        "charge_burial_penalty": design.CHARGE_BURIAL_PENALTY,
        "wild_type": {
            "6PPDQ_affinity": round(wt_top[0].affinity, 2),
            "6PPD_affinity": round(wt_p_top[0].affinity, 2),
            "selectivity": round(wt_sel, 2),
            "interface": wt_metrics,
            "top5_6PPDQ": [round(p.affinity, 2) for p in wt_top],
        },
        "designed": {
            "6PPDQ_affinity": round(mut_pose.affinity, 2),
            "6PPD_affinity": round(mut_p_top[0].affinity, 2),
            "selectivity": round(mut_sel, 2),
            "interface": mut_metrics,
            "top5_6PPDQ": [round(p.affinity, 2) for p in mut_top],
        },
        "improvement": {
            "delta_6PPDQ_affinity": round(mut_pose.affinity - wt_top[0].affinity, 2),
            "delta_selectivity": round(mut_sel - wt_sel, 2),
        },
        "sequences": {
            "wild_type": seq,
            "designed": mutant_seq,
            "residue_range": [nums[0], nums[-1]] if nums else [],
            "n_differences": sum(1 for a, b in zip(seq, mutant_seq) if a != b),
        },
        "caveats": [
            "Rigid backbone; no backbone relaxation after mutation.",
            "No explicit solvation, desolvation or configurational entropy, "
            "so absolute affinities are not predicted - only ranked.",
            "Mutations were selected with the same scoring function used to "
            "evaluate them; blind re-docking at each acceptance step and the "
            "6PPD counter-screen mitigate but do not remove this "
            "circularity.",
            "Hydrogen bonds are counted by heavy-atom distance only, with no "
            "angular criterion.",
            "Designed side chains were not repacked against neighbouring "
            "wild-type side chains outside the designable set.",
            "Desolvation of buried charges is handled by an explicit, "
            "approximate penalty, not by a physical solvation model.",
        ],
    }
    out = out_dir / f"design_report_{chosen['pdb'].lower()}.json"
    out.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 70)
    print(f"{'':22}{'6PPD-Q':>9}{'6PPD':>9}{'selectivity':>13}")
    print(f"{'wild type ' + chosen['pdb']:22}"
          f"{report['wild_type']['6PPDQ_affinity']:>9.2f}"
          f"{report['wild_type']['6PPD_affinity']:>9.2f}"
          f"{report['wild_type']['selectivity']:>13.2f}")
    print(f"{'designed':22}"
          f"{report['designed']['6PPDQ_affinity']:>9.2f}"
          f"{report['designed']['6PPD_affinity']:>9.2f}"
          f"{report['designed']['selectivity']:>13.2f}")
    print(f"\nH-bonds to quinone carbonyls: "
          f"WT {wt_metrics['hbonds_to_quinone_O']} -> "
          f"designed {mut_metrics['hbonds_to_quinone_O']} "
          f"{mut_metrics['hbond_partners']}")
    print(f"mutations: {', '.join(m.name for m in muts) or '(none)'}")
    print(f"sequence differences: {report['sequences']['n_differences']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
