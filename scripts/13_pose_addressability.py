#!/usr/bin/env python3
"""Stage 13: is a quinone carbonyl reachable in any accessible binding mode?

The design loop conditions on one docked pose - the best-scoring one - and
then tries to engineer recognition of the carbonyls in that pose. With a
directional hydrogen-bond objective in place, that produced essentially
nothing: almost no position in the lipocalin calyx can donate a
geometrically valid hydrogen bond to a carbonyl in the top pose.

That could mean two very different things:

1. the carbonyls happen to be unreachable *in that pose*, while another
   accessible binding mode presents them perfectly well, or
2. no accessible binding mode presents them, in which case carbonyl
   recognition is not achievable on this scaffold at all.

Those have opposite consequences, so this stage distinguishes them. It docks
6PPD-quinone, keeps the top poses within an energy window, and for each pose
scans every pocket position over every donating residue type and rotamer -
clash-filtered against both protein and ligand - to find the best hydrogen
bond that *could* be built there.

The output is a binding mode to design against, or the conclusion that there
is not one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import design, dock, ligand, rotamers, scoring
from ppdq import pdbtools as pt


def quinone_oxygens(mol: Chem.Mol) -> list[int]:
    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    return [m[0] for m in mol.GetSubstructMatches(patt)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--scaffolds", nargs="*",
                    default=["4IAW", "1RBP", "1XKI", "1BBP", "1ADL"])
    ap.add_argument("--n-poses", type=int, default=8)
    ap.add_argument("--energy-window", type=float, default=1.5,
                    help="keep poses within this many kcal/mol of the best")
    ap.add_argument("--n-starts", type=int, default=20)
    ap.add_argument("--n-confs", type=int, default=250)
    ap.add_argument("--max-rotamers", type=int, default=15)
    args = ap.parse_args()

    screen = json.loads((args.root / "results" / "scaffold_screen" /
                         "scaffold_screen.json").read_text())
    centres = {s["pdb"]: s["pocket"]["centroid"]
               for s in screen["scaffolds"] if "pocket" in s}

    lib = rotamers.RotamerLibrary.load(args.root / "data" / "rotamers.npz")
    mol = ligand.build("6PPDQ")
    mol, recs = ligand.generate_conformers(mol, n_confs=args.n_confs,
                                           max_keep=40)
    strain = {r["conf_id"]: r["relative_energy"] for r in recs}
    o_idx = quinone_oxygens(mol)
    print(f"6PPD-quinone: {len(o_idx)} carbonyl oxygens, "
          f"{mol.GetNumConformers()} conformers")

    report = {"settings": {"n_poses": args.n_poses,
                           "energy_window": args.energy_window,
                           "max_rotamers": args.max_rotamers,
                           "donor_types": list(design.DONOR_TYPES),
                           "clash_cutoff_A": design.CLASH_CUTOFF},
              "scaffolds": []}

    for sc in args.scaffolds:
        path = args.root / "data" / "scaffolds" / f"{sc}_A.pdb"
        if not path.exists() or sc not in centres:
            print(f"\n{sc}: no prepared scaffold, skipping")
            continue
        atoms = pt.atom_array(path)
        receptor = scoring.type_protein(atoms)
        box = dock.Box.cubic(np.array(centres[sc], dtype=float), edge=21.0)

        poses, _ = dock.dock(mol, receptor, box, conf_strain=strain,
                             n_starts=args.n_starts)
        top = dock.finalize(poses, mol, receptor, rms_cut=1.5,
                            max_out=args.n_poses)
        best_aff = top[0].affinity
        kept = [p for p in top if p.affinity - best_aff <= args.energy_window]

        print(f"\n=== {sc}: {len(kept)} poses within "
              f"{args.energy_window} kcal/mol of {best_aff:.2f} ===")

        entry = {"scaffold": sc, "best_affinity": round(best_aff, 2),
                 "poses": []}
        for pi, pose in enumerate(kept):
            lig_coords = pose.coords
            acc = lig_coords[o_idx]
            found = design.addressable_hbonds(
                atoms, acc, lib, lig_coords=lig_coords,
                max_rotamers=args.max_rotamers,
            )
            n_addressable = sum(1 for f in found if f["best_score"] >= 0.5)
            rec = {
                "pose": pi + 1,
                "affinity": round(pose.affinity, 2),
                "carbonyls": found,
                "n_addressable": n_addressable,
            }
            entry["poses"].append(rec)
            summary = ", ".join(
                f"O{f['carbonyl']}: "
                + (f"{f['best_score']:.2f} via {f['position']}->"
                   f"{f['residue']}" if f["best_score"] > 0 else "none")
                for f in found
            )
            print(f"  pose {pi + 1} ({pose.affinity:6.2f}): {summary}")

        best_pose = max(entry["poses"],
                        key=lambda r: (r["n_addressable"],
                                       sum(c["best_score"]
                                           for c in r["carbonyls"])))
        entry["recommended_pose"] = best_pose["pose"]
        entry["max_addressable"] = best_pose["n_addressable"]
        entry["total_hbond_potential"] = round(
            sum(c["best_score"] for c in best_pose["carbonyls"]), 2)
        print(f"  -> best pose {best_pose['pose']}: "
              f"{best_pose['n_addressable']}/{len(o_idx)} carbonyls "
              f"addressable, total potential "
              f"{entry['total_hbond_potential']:.2f}")
        report["scaffolds"].append(entry)

    out = args.root / "results" / "pose_addressability.json"
    out.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 74)
    print(f"{'scaffold':10}{'best aff':>10}{'poses':>7}"
          f"{'addressable':>13}{'HB potential':>14}")
    for e in report["scaffolds"]:
        print(f"{e['scaffold']:10}{e['best_affinity']:>10.2f}"
              f"{len(e['poses']):>7}{e['max_addressable']:>13}"
              f"{e['total_hbond_potential']:>14.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
