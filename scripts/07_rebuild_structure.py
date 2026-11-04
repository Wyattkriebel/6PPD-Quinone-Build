#!/usr/bin/env python3
"""Rebuild a designed structure from its report, deterministically.

A design report records, for every accepted mutation, the position, the new
residue and the index of the rotamer chosen from ``data/rotamers.npz``. That
is enough to regenerate the exact mutant coordinates without re-running the
search, which makes the structure files reproducible from the report alone
and provides a provenance check on them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ppdq import design, rotamers
from ppdq import pdbtools as pt


def rebuild(report: dict, root: Path, lib: rotamers.RotamerLibrary):
    sc = report["scaffold"]
    scaffold = root / "data" / "scaffolds" / f"{sc['pdb']}_{sc['chain']}.pdb"
    if not scaffold.exists():
        raise SystemExit(f"missing scaffold {scaffold}; run stage 3 first")
    atoms = pt.atom_array(scaffold)
    seq, nums = pt.sequence(scaffold, sc["chain"])

    muts = []
    for rec in report["mutations"]:
        idx = np.flatnonzero(
            (atoms.res_seqs == rec["resseq"]) & (atoms.chain_ids == rec["chain"])
        )
        if not len(idx):
            raise SystemExit(f"residue {rec['resseq']} not found in {scaffold}")
        names = {str(atoms.atom_names[i]): i for i in idx}
        found_wt = str(atoms.res_names[idx[0]])
        if found_wt != rec["from"]:
            raise SystemExit(
                f"residue {rec['resseq']} is {found_wt}, report says "
                f"{rec['from']} - scaffold and report disagree"
            )
        pos = design.Position(
            chain=rec["chain"], resseq=rec["resseq"], wt=found_wt,
            n=atoms.coords[names["N"]], ca=atoms.coords[names["CA"]],
            c=atoms.coords[names["C"]],
            side_idx=np.array([i for i in idx
                               if str(atoms.atom_names[i]) not in rotamers.BACKBONE]),
            bb_idx=np.array([i for i in idx
                             if str(atoms.atom_names[i]) in rotamers.BACKBONE]),
        )
        ri = rec["rotamer_index"]
        coords = rotamers.to_global(
            lib.rotamers[rec["to"]][ri], pos.n, pos.ca, pos.c
        )
        opt = design.Option(rec["to"], ri, coords,
                            rec["e_ligand"], rec["e_environment"],
                            rec["hbonds_to_quinone_O"])
        muts.append(design.Mutation(pos, rec["to"], opt,
                                    rec["wt_total"], rec["wt_hbonds_to_quinone_O"]))

    mutant, _ = design.apply_mutations(atoms, muts, lib)
    rebuilt_seq = design.mutate_sequence(seq, nums, muts)
    return mutant, rebuilt_seq, muts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--reports", nargs="*", type=Path,
                    help="design report JSONs (default: all in results/design)")
    args = ap.parse_args()

    design_dir = args.root / "results" / "design"
    reports = args.reports or sorted(design_dir.glob("design_report*.json"))
    if not reports:
        raise SystemExit("no design reports found; run stage 4 first")

    lib = rotamers.RotamerLibrary.load(args.root / "data" / "rotamers.npz")

    for path in reports:
        report = json.loads(path.read_text())
        pdb_id = report["scaffold"]["pdb"]
        mutant, seq, muts = rebuild(report, args.root, lib)

        out = design_dir / f"{pdb_id}_designed.pdb"
        design.write_pdb(mutant, out,
                         title=f"designed 6PPD-quinone binder from {pdb_id}")

        # Provenance check: the structure on disk must agree with the report.
        check_seq, check_nums = pt.sequence(out, report["scaffold"]["chain"])
        expected = report["sequences"]["designed"]
        if check_seq != expected:
            diffs = [
                f"{check_nums[i]}:{expected[i]}->{check_seq[i]}"
                for i in range(min(len(check_seq), len(expected)))
                if check_seq[i] != expected[i]
            ]
            raise SystemExit(
                f"{pdb_id}: rebuilt structure disagrees with the report "
                f"sequence at {len(diffs)} positions: {diffs[:8]}"
            )
        if check_seq != seq:
            raise SystemExit(f"{pdb_id}: internal sequence mismatch")

        n_diff = sum(1 for a, b in zip(report["sequences"]["wild_type"],
                                       check_seq) if a != b)
        print(f"{pdb_id}: rebuilt {len(muts)} mutations "
              f"({', '.join(m.name for m in muts) or 'none'})")
        print(f"        {len(mutant)} atoms, sequence verified against the "
              f"report, {n_diff} differences from wild type")
        print(f"        wrote {out}")


if __name__ == "__main__":
    main()
