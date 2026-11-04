#!/usr/bin/env python3
"""Stage 8: matched head-to-head evaluation of wild type vs designed.

Stage 4's internal numbers come from many docking runs made during a search.
This script is the authoritative comparison: it docks both ligands into both
structures with **identical settings, identical conformer ensembles and
identical random seeds**, so the only thing differing between runs is the
thing being tested.

It repeats the whole measurement over several seeds, because a stochastic
search yields a distribution rather than a number. A design whose apparent
gain is smaller than that spread has not been shown to do anything, and this
script reports the spread so that call can be made honestly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import design, dock, ligand, scoring
from ppdq import pdbtools as pt


def prep(name: str, n_confs: int):
    mol = ligand.build(name)
    mol, recs = ligand.generate_conformers(mol, n_confs=n_confs, max_keep=40)
    return mol, {r["conf_id"]: r["relative_energy"] for r in recs}


def quinone_oxygen_indices(mol: Chem.Mol) -> list[int]:
    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    return [m[0] for m in mol.GetSubstructMatches(patt)]


def dock_one(atoms, mol, strain, centre, edge, n_starts, seed):
    receptor = scoring.type_protein(atoms)
    box = dock.Box.cubic(centre, edge=edge)
    poses, _ = dock.dock(mol, receptor, box, conf_strain=strain,
                         n_starts=n_starts, seed=seed)
    return dock.finalize(poses, mol, receptor, max_out=3)[0]


def hbonds_to_carbonyls(pose_coords, o_idx, atoms):
    rec = scoring.type_protein(atoms)
    don_idx = np.flatnonzero(rec.donor)
    if not len(don_idx) or not len(o_idx):
        return 0, []
    o = pose_coords[o_idx]
    d = np.linalg.norm(rec.coords[don_idx][:, None, :] - o[None, :, :], axis=-1)
    hits = np.argwhere((d >= design.HBOND_MIN) & (d <= design.HBOND_MAX))
    partners = sorted({
        f"{atoms.res_names[don_idx[i]]}{atoms.res_seqs[don_idx[i]]}"
        f":{atoms.atom_names[don_idx[i]]}" for i, _ in hits
    })
    return len(hits), partners


def stats(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=float)
    return {
        "mean": round(float(a.mean()), 2),
        "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2),
        "best": round(float(a.min()), 2),
        "values": [round(float(x), 2) for x in a],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--reports", nargs="*", type=Path)
    ap.add_argument("--n-starts", type=int, default=16)
    ap.add_argument("--n-confs", type=int, default=150)
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 2027, 90210])
    args = ap.parse_args()

    design_dir = args.root / "results" / "design"
    reports = args.reports or sorted(design_dir.glob("design_report*.json"))
    if not reports:
        raise SystemExit("no design reports found; run stage 4 first")

    print("preparing shared ligand ensembles (identical for every run) ...")
    qmol, qstrain = prep("6PPDQ", args.n_confs)
    pmol, pstrain = prep("6PPD", args.n_confs)
    o_idx = quinone_oxygen_indices(qmol)
    edge = max(20.0, ligand.shape_metrics(
        qmol, conf_id=qmol.GetConformers()[0].GetId())["max_dimension_A"] + 8.0)

    out_rows = []
    for path in reports:
        report = json.loads(path.read_text())
        sc = report["scaffold"]
        pdb_id, chain = sc["pdb"], sc["chain"]
        wt_path = args.root / "data" / "scaffolds" / f"{pdb_id}_{chain}.pdb"
        des_path = design_dir / f"{pdb_id}_designed.pdb"
        if not (wt_path.exists() and des_path.exists()):
            print(f"{pdb_id}: missing structures, skipping")
            continue

        wt_atoms = pt.atom_array(wt_path)
        des_atoms = pt.atom_array(des_path)
        centre = np.array(report["pocket"]["centroid"], dtype=float)
        n_mut = len(report["mutations"])

        print(f"\n=== {pdb_id} ({n_mut} mutations) "
              f"{len(args.seeds)} seeds x 4 dockings ===")
        res = {k: [] for k in ("wt_q", "wt_p", "ds_q", "ds_p")}
        best_pose = {"wt": None, "ds": None}
        for seed in args.seeds:
            wq = dock_one(wt_atoms, qmol, qstrain, centre, edge,
                          args.n_starts, seed)
            wp = dock_one(wt_atoms, pmol, pstrain, centre, edge,
                          args.n_starts, seed)
            dq = dock_one(des_atoms, qmol, qstrain, centre, edge,
                          args.n_starts, seed)
            dp = dock_one(des_atoms, pmol, pstrain, centre, edge,
                          args.n_starts, seed)
            res["wt_q"].append(wq.affinity)
            res["wt_p"].append(wp.affinity)
            res["ds_q"].append(dq.affinity)
            res["ds_p"].append(dp.affinity)
            if best_pose["wt"] is None or wq.affinity < best_pose["wt"].affinity:
                best_pose["wt"] = wq
            if best_pose["ds"] is None or dq.affinity < best_pose["ds"].affinity:
                best_pose["ds"] = dq
            print(f"  seed {seed:>6}: WT {wq.affinity:6.2f}/{wp.affinity:6.2f}  "
                  f"designed {dq.affinity:6.2f}/{dp.affinity:6.2f}  "
                  f"(6PPD-Q / 6PPD)")

        wt_sel = [q - p for q, p in zip(res["wt_q"], res["wt_p"])]
        ds_sel = [q - p for q, p in zip(res["ds_q"], res["ds_p"])]
        wt_hb, wt_part = hbonds_to_carbonyls(
            best_pose["wt"].coords, o_idx, wt_atoms)
        ds_hb, ds_part = hbonds_to_carbonyls(
            best_pose["ds"].coords, o_idx, des_atoms)

        # Docking is a minimisation, so a failed search can only ever report
        # a score that is too high. Across repeated stochastic searches the
        # minimum is therefore the better estimate of the attainable optimum,
        # and the spread measures search reliability rather than physical
        # uncertainty. Headline deltas use the minima; means are kept too.
        best_wt_q, best_ds_q = min(res["wt_q"]), min(res["ds_q"])
        best_wt_p, best_ds_p = min(res["wt_p"]), min(res["ds_p"])
        sel_best_wt = best_wt_q - best_wt_p
        sel_best_ds = best_ds_q - best_ds_p
        d_aff = float(best_ds_q - best_wt_q)
        d_sel = float(sel_best_ds - sel_best_wt)
        d_aff_mean = float(np.mean(res["ds_q"]) - np.mean(res["wt_q"]))
        d_sel_mean = float(np.mean(ds_sel) - np.mean(wt_sel))
        spread = float(max(np.std(res["wt_q"], ddof=1) if len(args.seeds) > 1 else 0,
                           np.std(res["ds_q"], ddof=1) if len(args.seeds) > 1 else 0))

        row = {
            "pdb": pdb_id,
            "n_mutations": n_mut,
            "mutations": [m["mutation"] for m in report["mutations"]],
            "n_seeds": len(args.seeds),
            "wild_type": {"6PPDQ": stats(res["wt_q"]), "6PPD": stats(res["wt_p"]),
                          "selectivity": stats(wt_sel),
                          "hbonds_to_quinone_O": wt_hb,
                          "hbond_partners": wt_part},
            "designed": {"6PPDQ": stats(res["ds_q"]), "6PPD": stats(res["ds_p"]),
                         "selectivity": stats(ds_sel),
                         "hbonds_to_quinone_O": ds_hb,
                         "hbond_partners": ds_part},
            "estimator": "best-of-seeds (minimum)",
            "selectivity_best": {"wild_type": round(sel_best_wt, 2),
                                 "designed": round(sel_best_ds, 2)},
            "delta_affinity_6PPDQ": round(d_aff, 2),
            "delta_selectivity": round(d_sel, 2),
            "delta_affinity_6PPDQ_mean": round(d_aff_mean, 2),
            "delta_selectivity_mean": round(d_sel_mean, 2),
            "seed_to_seed_sd": round(spread, 2),
            "affinity_gain_exceeds_noise": bool(abs(d_aff) > spread),
            "selectivity_gain_exceeds_noise": bool(abs(d_sel) > spread),
        }
        out_rows.append(row)

        print(f"  6PPD-Q   WT {row['wild_type']['6PPDQ']['mean']:+.2f}"
              f" +/- {row['wild_type']['6PPDQ']['sd']:.2f}   ->  designed "
              f"{row['designed']['6PPDQ']['mean']:+.2f}"
              f" +/- {row['designed']['6PPDQ']['sd']:.2f}")
        print(f"  selectivity WT {row['wild_type']['selectivity']['mean']:+.2f}"
              f"   ->  designed {row['designed']['selectivity']['mean']:+.2f}"
              f"   (delta {d_sel:+.2f}, seed noise {spread:.2f})")
        print(f"  H-bonds to carbonyls: {wt_hb} -> {ds_hb}  {ds_part}")

    out_rows.sort(key=lambda r: r["designed"]["6PPDQ"]["best"]
                  + r["selectivity_best"]["designed"])
    # Descriptive name so independent replicates accumulate side by side
    # instead of overwriting each other; the report reads all of them.
    # Include the scaffolds in the name: two runs over different reports with
    # the same settings would otherwise overwrite each other.
    tag = "-".join(r["pdb"] for r in out_rows) or "none"
    out = (args.root / "results" /
           f"evaluation_{tag}_nconfs{args.n_confs}_"
           f"seeds{len(args.seeds)}.json")
    out.write_text(json.dumps({
        "settings": {"n_starts": args.n_starts, "n_confs": args.n_confs,
                     "seeds": args.seeds, "box_edge_A": round(edge, 1)},
        "candidates": out_rows,
    }, indent=2))

    print("\n" + "=" * 76)
    print(f"{'scaffold':10}{'muts':>5}{'6PPD-Q':>18}{'selectivity':>16}"
          f"{'d(sel)':>9}{'noise':>8}")
    for r in out_rows:
        print(f"{r['pdb']:10}{r['n_mutations']:>5}"
              f"{r['designed']['6PPDQ']['mean']:>12.2f}"
              f" +/-{r['designed']['6PPDQ']['sd']:<4.2f}"
              f"{r['designed']['selectivity']['mean']:>12.2f}"
              f"{r['delta_selectivity']:>13.2f}{r['seed_to_seed_sd']:>8.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
