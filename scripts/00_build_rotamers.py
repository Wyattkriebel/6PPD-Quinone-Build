#!/usr/bin/env python3
"""Stage 0: harvest a side-chain rotamer library from high-resolution structures.

Rotamers are read in the local N-CA-C frame of each residue and clustered, so
every conformation the designer can graft is one observed in a crystal
structure. Writes ``data/rotamers.npz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ppdq import rotamers
from ppdq import pdbtools as pt

# Sub-angstrom / near-atomic entries, chosen for resolution and fold variety.
HIGH_RESOLUTION = [
    "1US0",  # aldose reductase, 0.66 A
    "2VB1",  # hen egg-white lysozyme, 0.65 A
    "1GCI",  # subtilisin, 0.78 A
    "2P74",  # CTX-M-9 beta-lactamase, 0.88 A
    "1EXR",  # calmodulin, 1.0 A
    "1A6M",  # myoglobin, 1.0 A
    "3NIR",  # crambin, 0.48 A
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--cut", type=float, default=0.8,
                    help="RMSD clustering cutoff in A")
    ap.add_argument("--max-per-type", type=int, default=40)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    pdb_dir = args.root / "data" / "pdb"
    for pid in HIGH_RESOLUTION:
        try:
            pt.fetch(pid, pdb_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"  could not fetch {pid}: {type(exc).__name__}")

    paths = sorted(pdb_dir.glob("*.pdb"))
    print(f"harvesting rotamers from {len(paths)} structures ...")

    cache = args.root / "data" / "rotamers.npz"
    lib = rotamers.ensure_library(
        paths, cache, rebuild=args.rebuild,
        cut=args.cut, max_per_type=args.max_per_type,
    )

    summary = lib.summary()
    print(f"{'res':5}{'rotamers':>10}{'atoms':>7}{'observed':>10}")
    for res in sorted(summary, key=lambda r: -summary[r]["observations"]):
        v = summary[res]
        print(f"{res:5}{v['n_rotamers']:>10}{v['n_atoms']:>7}"
              f"{v['observations']:>10}")

    missing = [r for r in rotamers.DESIGN_ALPHABET if r not in lib.rotamers]
    if missing:
        raise SystemExit(f"design alphabet incomplete, missing: {missing}")

    out = args.root / "results" / "rotamer_library.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "sources": [p.name for p in paths],
        "clustering_cutoff_A": args.cut,
        "library": summary,
    }, indent=2))
    print(f"\nall {len(rotamers.DESIGN_ALPHABET)} design residues covered")
    print(f"wrote {cache} and {out}")


if __name__ == "__main__":
    main()
