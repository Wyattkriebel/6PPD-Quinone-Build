#!/usr/bin/env python3
"""Stage 2: validate the docking engine by re-docking crystallographic ligands.

A scoring function and search algorithm are only worth trusting if they can
recover known binding modes. Each case below strips a ligand out of its own
crystal structure, re-docks it blind into a box around the original site, and
reports the symmetry-corrected RMSD of the recovered pose. Conventionally a
top-pose RMSD below 2.0 A counts as a success.

The lead case, duroquinone in NAD(P)H quinone oxidoreductase (1QRD), is a
genuine para-quinone in a protein pocket, so it directly probes whether the
function handles the chemistry 6PPD-quinone presents.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ppdq import ccd, dock, scoring
from ppdq import pdbtools as pt

# Cofactors must be curated rather than inferred from distance. In 1QRD both
# FAD and Cibacron Blue lie 3.0 A from duroquinone, but FAD is a genuine
# stacking partner while Cibacron Blue is a competitive inhibitor modelled at
# partial occupancy in the same site; including it blocks the quinone pocket
# and pushes the recovered pose from 1.5 A to 4.1 A.
CASES = [
    {
        "pdb": "1QRD", "ligand": "DQN", "cofactors": ["FAD"],
        "note": "duroquinone in quinone reductase - a para-quinone stacked on "
                "FAD; the chemistry closest to 6PPD-quinone",
    },
    {
        "pdb": "1RBP", "ligand": "RTL", "cofactors": [],
        "note": "retinol in serum retinol-binding protein - a hydrophobic "
                "ligand in a lipocalin calyx, the scaffold class used for design",
    },
    {
        "pdb": "3PTB", "ligand": "BEN", "cofactors": [],
        "note": "benzamidine in trypsin - classic rigid-ligand benchmark",
    },
    {
        "pdb": "1STP", "ligand": "BTN", "cofactors": [],
        "note": "biotin in streptavidin - classic high-affinity benchmark",
    },
]


def run_case(pdb_id: str, lig_code: str, note: str, cofactors: list[str],
             root: Path, n_starts: int, verbose: bool) -> dict:
    pdb_dir = root / "data" / "pdb"
    ccd_dir = root / "data" / "ccd"

    pdb_path = pt.fetch(pdb_id, pdb_dir)
    cif_path = ccd.fetch_cif(lig_code, ccd_dir)
    mol_noh, names = ccd.build_component(cif_path)
    xtal = ccd.crystal_coords(pdb_path, lig_code, names)
    present = ~np.isnan(xtal[:, 0])

    # Receptor: protein plus the explicitly curated cofactors only.
    prot = pt.atom_array(pdb_path)
    het_typed = None
    included_het: list[str] = []
    if cofactors:
        het = pt.hetero_atom_array(pdb_path, include=set(cofactors))
        if het is not None and len(het):
            # Keep only copies that actually contact this ligand's site.
            tree = cKDTree(xtal[present])
            groups: dict[tuple, list[int]] = {}
            for i in range(len(het)):
                groups.setdefault(
                    (het.chain_ids[i], int(het.res_seqs[i]), het.res_names[i]), []
                ).append(i)
            keep = np.zeros(len(het), dtype=bool)
            for key, idxs in groups.items():
                dmin = tree.query(het.coords[idxs])[0].min()
                if dmin < 8.0:
                    keep[idxs] = True
                    included_het.append(f"{key[2]}{key[1]}{key[0]} ({dmin:.1f} A)")
            het = het.subset(keep)
            if len(het):
                het_typed = scoring.type_by_element(het)

    receptor = scoring.concat(scoring.type_protein(prot), het_typed)

    mol, strain = ccd.embed_ensemble(mol_noh)
    box = dock.Box.around(xtal[present], margin=7.0)

    poses, _ = dock.dock(
        mol, receptor, box, conf_strain=strain,
        n_starts=n_starts, n_mc=10, verbose=verbose,
    )
    top = dock.finalize(poses, mol, receptor, rms_cut=1.5, max_out=5)

    rmsds = [
        dock.symmetry_rmsd(mol_noh, xtal, p.coords, mask=present) for p in top
    ]
    bd = dock.rescore(top[0], mol, receptor)

    result = {
        "pdb_id": pdb_id,
        "ligand": lig_code,
        "note": note,
        "n_ligand_heavy_atoms": int(present.sum()),
        "receptor_atoms": len(receptor),
        "cofactors_included": included_het,
        "cofactors_requested": cofactors,
        "box_size_A": [round(float(s), 1) for s in box.size],
        "top_pose_rmsd_A": round(rmsds[0], 2),
        "best_of_top5_rmsd_A": round(min(rmsds), 2),
        "rmsd_rank_of_best": int(np.argmin(rmsds)) + 1,
        "top_pose_score": round(top[0].affinity, 2),
        "score_breakdown": bd,
        "success_top1": bool(rmsds[0] < 2.0),
        "success_top5": bool(min(rmsds) < 2.0),
    }

    out_dir = root / "results" / "validation"
    dock.write_poses(
        top, mol, out_dir / f"{pdb_id}_{lig_code}_redock.sdf",
        extra=[{"rmsd_to_crystal": f"{r:.2f}"} for r in rmsds],
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--n-starts", type=int, default=16)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    results = []
    for case in CASES:
        pdb_id, lig, note = case["pdb"], case["ligand"], case["note"]
        print(f"\n=== re-docking {lig} into {pdb_id} ===")
        print(f"    {note}")
        try:
            r = run_case(pdb_id, lig, note, case["cofactors"], args.root,
                         args.n_starts, not args.quiet)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            results.append({"pdb_id": pdb_id, "ligand": lig, "error": str(exc)})
            continue
        results.append(r)
        flag = "PASS" if r["success_top1"] else (
            "PASS(top5)" if r["success_top5"] else "FAIL")
        print(f"    cofactors kept: {r['cofactors_included'] or 'none'}")
        print(f"    top-pose RMSD {r['top_pose_rmsd_A']} A   "
              f"best-of-5 {r['best_of_top5_rmsd_A']} A (rank "
              f"{r['rmsd_rank_of_best']})   score {r['top_pose_score']}  -> {flag}")

    ok = [r for r in results if r.get("success_top1")]
    summary = {
        "cases": results,
        "n_cases": len(results),
        "n_top1_success": len(ok),
    }
    out = args.root / "results" / "validation" / "docking_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n{len(ok)}/{len(results)} cases recovered the crystal pose "
          f"as the top-ranked solution")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
