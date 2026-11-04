#!/usr/bin/env python3
"""Stage 5 (optional): prepare the GPU de-novo track, or rank its output.

Without ``--designs`` this writes the ligand file and command templates the
GPU stage needs. With ``--designs DIR`` it re-docks 6PPD-quinone and 6PPD
into every predicted structure in that directory, so de-novo candidates are
ranked on exactly the same basis as the template-based design from stage 4.

The generative models themselves (RFdiffusion-AA, LigandMPNN, a structure
predictor) need a GPU and large weights and are not run here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ppdq import denovo, ligand


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--designs", type=Path,
                    help="directory of predicted design PDBs to rank")
    ap.add_argument("--n-designs", type=int, default=1000)
    ap.add_argument("--n-starts", type=int, default=16)
    ap.add_argument("--n-confs", type=int, default=150)
    args = ap.parse_args()

    qmol = ligand.build("6PPDQ")
    qmol, qrec = ligand.generate_conformers(qmol, n_confs=args.n_confs,
                                            max_keep=30)
    qstrain = {r["conf_id"]: r["relative_energy"] for r in qrec}

    if not args.designs:
        workdir = args.root / "results" / "denovo"
        best = min(qrec, key=lambda r: r["mmff94s_energy"])["conf_id"]
        job = denovo.prepare(qmol, workdir, conf_id=best,
                             n_designs=args.n_designs)
        print(f"wrote de-novo job inputs to {workdir}")
        print(f"  ligand:   {job.ligand_sdf.name}")
        print(f"  contig:   {job.contig} residues")
        print(f"  designs:  {job.n_designs}")
        print(f"\nnext: follow {workdir / 'COMMANDS.md'} on a GPU host, then")
        print(f"      rerun with --designs <predicted structures dir>")
        return

    pmol = ligand.build("6PPD")
    pmol, prec = ligand.generate_conformers(pmol, n_confs=args.n_confs,
                                            max_keep=30)
    pstrain = {r["conf_id"]: r["relative_energy"] for r in prec}

    pdbs = sorted(args.designs.glob("*.pdb"))
    if not pdbs:
        raise SystemExit(f"no .pdb files found in {args.designs}")
    print(f"ranking {len(pdbs)} de-novo designs ...")

    rows = denovo.rank_designs(
        pdbs, qmol, qstrain, counter_mol=pmol, counter_strain=pstrain,
        n_starts=args.n_starts,
    )
    out = args.root / "results" / "denovo" / "denovo_ranking.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))

    print(f"\n{'design':40}{'6PPD-Q':>9}{'6PPD':>8}{'sel':>7}")
    for r in rows[:25]:
        if "error" in r:
            continue
        print(f"{r['design'][:40]:40}{r['6PPDQ_affinity']:>9.2f}"
              f"{r.get('6PPD_affinity', float('nan')):>8.2f}"
              f"{r.get('selectivity', float('nan')):>+7.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
