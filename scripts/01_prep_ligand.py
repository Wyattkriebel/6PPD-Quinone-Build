#!/usr/bin/env python3
"""Stage 1: build and characterise 6PPD-quinone (and 6PPD as a counter-screen).

Outputs
-------
structure/6PPDQ_3D.sdf      low-energy conformer ensemble of the target
structure/6PPDQ_best.pdb    single best conformer, for docking/visualisation
structure/6PPD_ref_3D.sdf   same for the parent compound
results/ligand_report.json  descriptors, pharmacophore, shape metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ppdq import ligand


def run(root: Path, n_confs: int) -> dict:
    report: dict = {}
    for name in ("6PPDQ", "6PPD"):
        mol = ligand.build(name)
        mol, records = ligand.generate_conformers(mol, n_confs=n_confs)
        best = min(records, key=lambda r: r["mmff94s_energy"])["conf_id"]

        stem = "6PPDQ_3D" if name == "6PPDQ" else "6PPD_ref_3D"
        ligand.write_sdf(mol, root / "structure" / f"{stem}.sdf", records)
        ligand.write_pdb(
            mol,
            root / "structure" / f"{name}_best.pdb",
            conf_id=best,
            resname="PDQ" if name == "6PPDQ" else "PPD",
        )

        feats = ligand.pharmacophore(mol, conf_id=best)
        report[name] = {
            "reference": ligand.REFERENCE[name],
            "descriptors": ligand.descriptors(mol),
            "shape": ligand.shape_metrics(mol, conf_id=best),
            "quinone_axis": ligand.quinone_dipole_axis(mol, conf_id=best),
            "n_conformers_kept": len(records),
            "conformer_energies": records,
            "pharmacophore": [f.to_dict() for f in feats],
            "pharmacophore_counts": {
                k: sum(1 for f in feats if f.kind == k)
                for k in ligand.PHARMACOPHORE_SMARTS
            },
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--n-confs", type=int, default=300)
    args = ap.parse_args()

    report = run(args.root, args.n_confs)
    out = args.root / "results" / "ligand_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    for name, r in report.items():
        d = r["descriptors"]
        print(f"[{name}] CID {r['reference']['cid']}  {d['formula']}  "
              f"MW {d['mw']}  cLogP {d['clogp']}  TPSA {d['tpsa']}  "
              f"HBD {d['hbd']} HBA {d['hba']}  rot {d['rotatable_bonds']}  "
              f"vol {d['vdw_volume_A3']} A^3")
        print(f"         conformers kept: {r['n_conformers_kept']}  "
              f"max dim {r['shape']['max_dimension_A']} A  "
              f"extents {r['shape']['principal_extents_A']}")
        print(f"         pharmacophore: {r['pharmacophore_counts']}")
        if r["quinone_axis"]["available"]:
            print(f"         quinone O...O axis: "
                  f"{r['quinone_axis']['o_o_distance_A']} A")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
