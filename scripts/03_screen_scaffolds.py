#!/usr/bin/env python3
"""Stage 3: screen candidate scaffolds for a pocket that can host 6PPD-quinone.

For every scaffold the script detects pockets, checks shape compatibility with
the ligand, docks 6PPD-quinone into the best-fitting pocket, and docks the
parent compound 6PPD into the same site as a selectivity counter-screen.

Where the scaffold was solved with a ligand bound, the distance from the
detected pocket centroid to that ligand validates the pocket detector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ppdq import dock, ligand, pocket, scoring
from ppdq import pdbtools as pt

# Scaffold panel. Lipocalins dominate because the family's eight-stranded
# beta-barrel presents a single deep, largely hydrophobic calyx closed by four
# hypervariable loops - the structural basis of the engineered "Anticalin"
# binders - which is the right shape for a 12.8 A, 292 A^3 amphipathic ligand.
PANEL = [
    {"pdb": "1XKI", "family": "lipocalin", "native": None,
     "note": "human tear lipocalin (LCN1), promiscuous lipophile carrier"},
    {"pdb": "1L6M", "family": "lipocalin", "native": "DBS",
     "note": "human siderocalin / NGAL (LCN2), catecholate-binding calyx"},
    {"pdb": "3S26", "family": "lipocalin", "native": None,
     "note": "murine siderocalin (LCN2)"},
    {"pdb": "4IAW", "family": "lipocalin", "native": "LIZ",
     "note": "engineered human LCN2 Anticalin (C26) - reprogramming precedent"},
    {"pdb": "1BBP", "family": "lipocalin", "native": "BLV",
     "note": "bilin-binding protein, classic Anticalin parent scaffold"},
    {"pdb": "1EW3", "family": "lipocalin", "native": None,
     "note": "horse allergen Equ c 1"},
    {"pdb": "1RBP", "family": "lipocalin", "native": "RTL",
     "note": "serum retinol-binding protein"},
    {"pdb": "1BEB", "family": "lipocalin", "native": None,
     "note": "bovine beta-lactoglobulin"},
    {"pdb": "1ADL", "family": "FABP", "native": "ACD",
     "note": "adipocyte lipid-binding protein"},
    {"pdb": "1LIB", "family": "FABP", "native": None,
     "note": "adipocyte lipid-binding protein, apo"},
    {"pdb": "1D4A", "family": "flavoenzyme", "native": "FAD",
     "note": "human NQO1 - natural quinone-binding site (FAD-dependent)"},
]


def prepare_ligands(n_confs: int):
    out = {}
    for name in ("6PPDQ", "6PPD"):
        mol = ligand.build(name)
        mol, records = ligand.generate_conformers(mol, n_confs=n_confs, max_keep=40)
        strain = {r["conf_id"]: r["relative_energy"] for r in records}
        best = min(records, key=lambda r: r["mmff94s_energy"])["conf_id"]
        out[name] = {
            "mol": mol,
            "strain": strain,
            "shape": ligand.shape_metrics(mol, conf_id=best),
            "volume": ligand.descriptors(mol)["vdw_volume_A3"],
        }
    return out


def choose_pocket(pockets, lig_vol: float, lig_dim: float):
    """Pick the pocket most likely to host the ligand.

    Ranked on enclosure and size compatibility rather than raw volume: the
    biggest surface groove is often a crystal-packing artefact, whereas the
    lipocalin calyx is deep and fully enclosed.
    """
    best, best_score = None, -np.inf
    for pk in pockets:
        fit = pocket.ligand_fits(pk, lig_vol, lig_dim)
        # Prefer volume ~1-4x the ligand, high buriedness, enough length.
        ratio = fit["volume_ratio"]
        vol_term = -abs(np.log(max(ratio, 1e-3) / 2.0))
        score = (
            2.0 * vol_term
            + 0.6 * pk.max_buriedness
            + (1.5 if fit["length_ok"] else -2.0)
        )
        if score > best_score:
            best, best_score = pk, score
    return best


def run_scaffold(entry: dict, ligs: dict, root: Path, n_starts: int) -> dict:
    pdb_dir = root / "data" / "pdb"
    path = pt.fetch(entry["pdb"], pdb_dir)
    summary = pt.summarise(path)
    chain = entry.get("chain") or pt.largest_chain(summary)

    clean = root / "data" / "scaffolds" / f"{entry['pdb']}_{chain}.pdb"
    pt.write_clean_chain(path, chain, clean)
    atoms = pt.atom_array(clean)
    seq, nums = pt.sequence(clean, chain)

    pockets = pocket.detect(atoms)
    q = ligs["6PPDQ"]
    lig_dim = q["shape"]["max_dimension_A"]
    chosen = choose_pocket(pockets, q["volume"], lig_dim)
    if chosen is None:
        return {"pdb": entry["pdb"], "error": "no pocket detected"}

    # Validate the detector against the crystallographic ligand, if any.
    native_check = None
    if entry.get("native"):
        # A structure may hold several copies of its ligand, one per chain.
        # Averaging them all would put the "centroid" in empty space, so
        # compare against the nearest individual copy.
        nat = pt.hetero_atom_array(path, include={entry["native"]})
        if nat is not None and len(nat):
            copies: dict[tuple, list[int]] = {}
            for i in range(len(nat)):
                copies.setdefault(
                    (str(nat.chain_ids[i]), int(nat.res_seqs[i])), []
                ).append(i)
            dists = {
                key: float(np.linalg.norm(
                    chosen.centroid - nat.coords[idxs].mean(axis=0)))
                for key, idxs in copies.items()
            }
            best_copy = min(dists, key=dists.get)
            native_check = {
                "ligand": entry["native"],
                "n_copies": len(copies),
                "nearest_copy": f"{best_copy[0]}{best_copy[1]}",
                "centroid_distance_A": round(dists[best_copy], 2),
                "overlaps": bool(dists[best_copy] < 6.0),
            }
        else:
            native_check = {"ligand": entry["native"], "error": "not found"}

    receptor = scoring.type_protein(atoms)
    box = dock.Box.cubic(chosen.centroid, edge=max(20.0, lig_dim + 8.0))

    results = {}
    for name in ("6PPDQ", "6PPD"):
        poses, _ = dock.dock(
            ligs[name]["mol"], receptor, box,
            conf_strain=ligs[name]["strain"], n_starts=n_starts,
        )
        top = dock.finalize(poses, ligs[name]["mol"], receptor, max_out=5)
        bd = dock.rescore(top[0], ligs[name]["mol"], receptor)
        results[name] = {
            "best_affinity": round(top[0].affinity, 2),
            "best_total": round(top[0].total, 2),
            "strain": round(top[0].strain, 2),
            "terms": bd["weighted"],
            "top5": [round(p.affinity, 2) for p in top],
        }
        if name == "6PPDQ":
            out_dir = root / "results" / "scaffold_screen"
            dock.write_poses(top, ligs[name]["mol"],
                             out_dir / f"{entry['pdb']}_{chain}_6PPDQ.sdf")

    sel = results["6PPDQ"]["best_affinity"] - results["6PPD"]["best_affinity"]
    return {
        "pdb": entry["pdb"],
        "family": entry["family"],
        "note": entry["note"],
        "title": summary.title[:90],
        "resolution": summary.resolution,
        "chain": chain,
        "length": len(seq),
        "sequence": seq,
        "residue_numbers": [nums[0], nums[-1]] if nums else [],
        "n_pockets": len(pockets),
        "pocket": chosen.summary(),
        "fit": pocket.ligand_fits(chosen, q["volume"], lig_dim),
        "native_ligand_check": native_check,
        "docking": results,
        "selectivity_6PPDQ_vs_6PPD": round(sel, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--n-starts", type=int, default=20)
    ap.add_argument("--n-confs", type=int, default=250)
    ap.add_argument("--only", nargs="*", help="restrict to these PDB ids")
    args = ap.parse_args()

    print("preparing ligand ensembles ...")
    ligs = prepare_ligands(args.n_confs)
    q = ligs["6PPDQ"]
    print(f"  6PPD-quinone: {q['volume']} A^3, max dim "
          f"{q['shape']['max_dimension_A']} A, "
          f"{len(q['strain'])} conformers")

    panel = PANEL
    if args.only:
        wanted = {s.upper() for s in args.only}
        panel = [e for e in panel if e["pdb"].upper() in wanted]

    rows = []
    for entry in panel:
        print(f"\n=== {entry['pdb']}  ({entry['family']}) {entry['note']}")
        try:
            r = run_scaffold(entry, ligs, args.root, args.n_starts)
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED {type(exc).__name__}: {exc}")
            rows.append({"pdb": entry["pdb"], "error": str(exc)})
            continue
        if "error" in r:
            print(f"    {r['error']}")
            rows.append(r)
            continue
        pk = r["pocket"]
        print(f"    pocket: {pk['volume_A3']} A^3, buriedness {pk['max_buriedness']}, "
              f"{pk['n_lining_residues']} lining residues, "
              f"hydrophobic {pk['hydrophobic_fraction']}, "
              f"aromatic {pk['aromatic_fraction']}")
        if r["native_ligand_check"]:
            nc = r["native_ligand_check"]
            if "centroid_distance_A" in nc:
                print(f"    detector check vs {nc['ligand']}: "
                      f"{nc['centroid_distance_A']} A from pocket centroid "
                      f"({'overlaps' if nc['overlaps'] else 'MISS'})")
        print(f"    6PPD-Q {r['docking']['6PPDQ']['best_affinity']:>6.2f}   "
              f"6PPD {r['docking']['6PPD']['best_affinity']:>6.2f}   "
              f"selectivity {r['selectivity_6PPDQ_vs_6PPD']:+.2f}")
        rows.append(r)

    ok = [r for r in rows if "docking" in r]
    ok.sort(key=lambda r: r["docking"]["6PPDQ"]["best_total"])

    out = args.root / "results" / "scaffold_screen" / "scaffold_screen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scaffolds": rows, "ligands": {
        k: {"volume_A3": v["volume"], "shape": v["shape"]} for k, v in ligs.items()
    }}, indent=2))

    print("\n" + "=" * 78)
    print(f"{'pdb':6} {'family':12} {'pocket A^3':>10} {'6PPD-Q':>8} "
          f"{'6PPD':>7} {'sel':>6}  pocket/ligand vol")
    for r in ok:
        print(f"{r['pdb']:6} {r['family']:12} {r['pocket']['volume_A3']:>10.0f} "
              f"{r['docking']['6PPDQ']['best_affinity']:>8.2f} "
              f"{r['docking']['6PPD']['best_affinity']:>7.2f} "
              f"{r['selectivity_6PPDQ_vs_6PPD']:>+6.2f}  "
              f"{r['fit']['volume_ratio']:.1f}x")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
