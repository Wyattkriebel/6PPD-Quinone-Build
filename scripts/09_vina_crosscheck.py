#!/usr/bin/env python3
"""Stage 9: cross-check everything against the real AutoDock Vina binary.

Two independent questions, answered separately.

**A. Is this repository's scoring function correct?**
    Every pose produced by the in-repo engine is handed to the official Vina
    binary with ``--score_only``, and the two scores are compared. This tests
    the *implementation* directly: same functional form, same published
    weights, independent code.

**B. Does the designed protein actually bind better?**
    Real Vina re-docks both ligands into the wild-type and designed
    structures from scratch, with its own search algorithm. The in-repo
    conclusion rested on a search that was shown to be intermittently
    unreliable in the designed pocket, so an independent search is the right
    arbiter.

Requires ``tools/vina`` (AutoDock Vina >= 1.2) plus meeko, prody and gemmi
for PDBQT preparation.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import ligand, scoring
from ppdq import pdbtools as pt

AFFINITY_RE = re.compile(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.?\d*)")
INTER_RE = re.compile(r"Final Intermolecular Energy\s*:\s*(-?\d+\.?\d*)")
RESULT_RE = re.compile(r"REMARK VINA RESULT:\s*(-?\d+\.?\d*)")

# Structures to compare, and the box centre for each scaffold.
TARGETS = [
    {"scaffold": "1RBP", "centre": None},
    {"scaffold": "4IAW", "centre": None},
]


def run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(str(c) for c in cmd)}\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    return proc.stdout


def prepare_ligand(venv_bin: Path, sdf: Path, out: Path) -> Path:
    run([str(venv_bin / "mk_prepare_ligand.py"), "-i", str(sdf), "-o", str(out)])
    if not out.exists():
        raise RuntimeError(f"ligand prep produced nothing for {sdf}")
    return out


def prepare_receptor(venv_bin: Path, pdb: Path, stem: Path) -> Path:
    out = stem.with_suffix(".pdbqt")
    if out.exists():
        return out
    run([str(venv_bin / "mk_prepare_receptor.py"), "--read_pdb", str(pdb),
         "-o", str(stem), "-p", "--allow_bad_res"])
    if not out.exists():
        raise RuntimeError(f"receptor prep produced nothing for {pdb}")
    return out


def vina_score_only(vina: Path, receptor: Path, lig: Path,
                    centre, size: float) -> tuple[float, float]:
    out = run([
        str(vina), "--receptor", str(receptor), "--ligand", str(lig),
        "--score_only",
        "--center_x", f"{centre[0]}", "--center_y", f"{centre[1]}",
        "--center_z", f"{centre[2]}",
        "--size_x", f"{size}", "--size_y", f"{size}", "--size_z", f"{size}",
    ])
    aff = AFFINITY_RE.search(out)
    inter = INTER_RE.search(out)
    if not aff:
        raise RuntimeError(f"could not parse Vina score_only output:\n{out[-1500:]}")
    return float(aff.group(1)), float(inter.group(1)) if inter else float("nan")


def vina_dock(vina: Path, receptor: Path, lig: Path, centre, size: float,
              out_pdbqt: Path, exhaustiveness: int, seed: int,
              cpu: int = 4) -> list[float]:
    run([
        str(vina), "--receptor", str(receptor), "--ligand", str(lig),
        "--center_x", f"{centre[0]}", "--center_y", f"{centre[1]}",
        "--center_z", f"{centre[2]}",
        "--size_x", f"{size}", "--size_y", f"{size}", "--size_z", f"{size}",
        "--exhaustiveness", str(exhaustiveness), "--seed", str(seed),
        "--cpu", str(cpu), "--out", str(out_pdbqt),
    ])
    return [float(m) for m in RESULT_RE.findall(out_pdbqt.read_text())]


def my_exact_score(pdb: Path, pose_coords: np.ndarray, n_rot: int,
                   mol: Chem.Mol, conf_id: int) -> float:
    """Re-score a pose with this repository's own exact (non-grid) function."""
    rec = scoring.type_protein(pt.atom_array(pdb))
    lig = scoring.type_ligand(mol, conf_id=conf_id)
    moved = scoring.TypedAtoms(pose_coords, lig.radii, lig.hydrophobic,
                               lig.donor, lig.acceptor)
    return float(scoring.score_pair_lists(moved, rec, n_rot=n_rot))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--vina", type=Path, default=None)
    ap.add_argument("--exhaustiveness", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--box", type=float, default=21.0)
    ap.add_argument("--skip-dock", action="store_true")
    args = ap.parse_args()

    root = args.root
    vina = args.vina or (root / "tools" / "vina")
    if not vina.exists():
        raise SystemExit(f"Vina binary not found at {vina}")
    venv_bin = root / ".venv" / "bin"
    work = root / "results" / "vina_xval"
    work.mkdir(parents=True, exist_ok=True)

    print(run([str(vina), "--version"]).strip().splitlines()[0])

    screen = json.loads(
        (root / "results" / "scaffold_screen" / "scaffold_screen.json").read_text()
    )
    centres = {s["pdb"]: s["pocket"]["centroid"]
               for s in screen["scaffolds"] if "pocket" in s}

    # ---- shared ligand inputs -------------------------------------------
    print("\npreparing ligand inputs ...")
    lig_pdbqt = {}
    mols = {}
    for name in ("6PPDQ", "6PPD"):
        mol = ligand.build(name)
        mol, recs = ligand.generate_conformers(mol, n_confs=200, max_keep=40)
        best = min(recs, key=lambda r: r["mmff94s_energy"])["conf_id"]
        sdf = work / f"{name}_single.sdf"
        w = Chem.SDWriter(str(sdf))
        w.write(mol, confId=best)
        w.close()
        lig_pdbqt[name] = prepare_ligand(venv_bin, sdf, work / f"{name}.pdbqt")
        mols[name] = mol
        print(f"  {name}: {lig_pdbqt[name].name}")

    n_rot = Chem.rdMolDescriptors.CalcNumRotatableBonds(mols["6PPDQ"])

    structures = {}
    for sc in ("1RBP", "4IAW"):
        wt_pdb = root / "data" / "scaffolds" / f"{sc}_A.pdb"
        ds_pdb = root / "results" / "design" / f"{sc}_designed.pdb"
        if not (wt_pdb.exists() and ds_pdb.exists()):
            continue
        structures[sc] = {
            "wild_type": (wt_pdb, prepare_receptor(venv_bin, wt_pdb,
                                                   work / f"{sc}_wt")),
            "designed": (ds_pdb, prepare_receptor(venv_bin, ds_pdb,
                                                  work / f"{sc}_designed")),
            "centre": centres[sc],
        }

    report: dict = {"vina_version": run([str(vina), "--version"]).strip(),
                    "box_edge_A": args.box,
                    "exhaustiveness": args.exhaustiveness,
                    "seeds": args.seeds}

    # ---- Part A: is the in-repo scoring function right? -----------------
    print("\n" + "=" * 72)
    print("A. scoring-function agreement: in-repo engine vs official Vina")
    print("=" * 72)
    rows = []
    for sc, info in structures.items():
        for which, label in (("wild_type", "wt"), ("designed", "designed")):
            pdb, rec_pdbqt = info[which]
            sdf_path = (root / "results" / "design" /
                        f"{sc}_{'wt' if which == 'wild_type' else 'designed'}"
                        f"_6PPDQ.sdf")
            if not sdf_path.exists():
                continue
            poses = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False)
                     if m is not None]
            for i, pose in enumerate(poses):
                single = work / f"pose_{sc}_{label}_{i + 1}.sdf"
                w = Chem.SDWriter(str(single))
                w.write(pose)
                w.close()
                pq = prepare_ligand(venv_bin, single,
                                    work / f"pose_{sc}_{label}_{i + 1}.pdbqt")
                v_aff, v_inter = vina_score_only(vina, rec_pdbqt, pq,
                                                 info["centre"], args.box)
                coords = np.array(pose.GetConformer().GetPositions())
                heavy = [a.GetIdx() for a in pose.GetAtoms()
                         if a.GetAtomicNum() > 1]
                mine = my_exact_score(pdb, coords[heavy], n_rot,
                                      mols["6PPDQ"],
                                      mols["6PPDQ"].GetConformers()[0].GetId())
                rows.append({
                    "structure": f"{sc} {label}", "pose": i + 1,
                    "in_repo": round(mine, 3),
                    "vina": round(v_aff, 3),
                    "vina_intermolecular": round(v_inter, 3),
                    "difference": round(mine - v_aff, 3),
                })
                print(f"  {sc:5} {label:9} pose {i + 1}: "
                      f"in-repo {mine:7.3f}   Vina {v_aff:7.3f}   "
                      f"diff {mine - v_aff:+.3f}")

    if rows:
        diffs = np.array([r["difference"] for r in rows])
        a = np.array([r["in_repo"] for r in rows])
        b = np.array([r["vina"] for r in rows])
        corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")
        report["scoring_agreement"] = {
            "n_poses": len(rows),
            "mean_signed_difference": round(float(diffs.mean()), 3),
            "mean_absolute_difference": round(float(np.abs(diffs).mean()), 3),
            "max_absolute_difference": round(float(np.abs(diffs).max()), 3),
            "pearson_r": round(corr, 4),
            "poses": rows,
        }
        print(f"\n  n = {len(rows)} poses")
        print(f"  mean signed difference   {diffs.mean():+.3f} kcal/mol")
        print(f"  mean absolute difference  {np.abs(diffs).mean():.3f} kcal/mol")
        print(f"  max absolute difference   {np.abs(diffs).max():.3f} kcal/mol")
        print(f"  Pearson r                 {corr:.4f}")

    # ---- Part B: independent re-docking --------------------------------
    if not args.skip_dock:
        print("\n" + "=" * 72)
        print("B. independent re-docking by official Vina "
              f"(exhaustiveness {args.exhaustiveness}, "
              f"{len(args.seeds)} seeds)")
        print("=" * 72)
        dock_rows = []
        for sc, info in structures.items():
            res: dict[str, dict[str, list[float]]] = {}
            for which in ("wild_type", "designed"):
                _, rec_pdbqt = info[which]
                res[which] = {}
                for lname in ("6PPDQ", "6PPD"):
                    vals = []
                    for seed in args.seeds:
                        outp = (work /
                                f"dock_{sc}_{which}_{lname}_s{seed}.pdbqt")
                        got = vina_dock(vina, rec_pdbqt, lig_pdbqt[lname],
                                        info["centre"], args.box, outp,
                                        args.exhaustiveness, seed)
                        vals.append(min(got) if got else float("nan"))
                    res[which][lname] = vals
                    print(f"  {sc:5} {which:10} {lname:6}: "
                          + "  ".join(f"{v:7.2f}" for v in vals)
                          + f"   best {min(vals):7.2f}")

            wt_q, wt_p = min(res["wild_type"]["6PPDQ"]), min(res["wild_type"]["6PPD"])
            ds_q, ds_p = min(res["designed"]["6PPDQ"]), min(res["designed"]["6PPD"])
            row = {
                "scaffold": sc,
                "wild_type": {"6PPDQ_best": round(wt_q, 2),
                              "6PPD_best": round(wt_p, 2),
                              "selectivity": round(wt_q - wt_p, 2),
                              "6PPDQ_all": [round(v, 2) for v in res["wild_type"]["6PPDQ"]]},
                "designed": {"6PPDQ_best": round(ds_q, 2),
                             "6PPD_best": round(ds_p, 2),
                             "selectivity": round(ds_q - ds_p, 2),
                             "6PPDQ_all": [round(v, 2) for v in res["designed"]["6PPDQ"]]},
                "delta_affinity": round(ds_q - wt_q, 2),
                "delta_selectivity": round((ds_q - ds_p) - (wt_q - wt_p), 2),
            }
            dock_rows.append(row)
            print(f"  -> {sc}: delta affinity {row['delta_affinity']:+.2f}, "
                  f"delta selectivity {row['delta_selectivity']:+.2f}")
        report["independent_docking"] = dock_rows

        print("\n" + "-" * 72)
        print(f"{'scaffold':10}{'6PPD-Q wt':>12}{'6PPD-Q des':>12}"
              f"{'d(aff)':>9}{'sel wt':>9}{'sel des':>9}{'d(sel)':>9}")
        for r in dock_rows:
            print(f"{r['scaffold']:10}{r['wild_type']['6PPDQ_best']:>12.2f}"
                  f"{r['designed']['6PPDQ_best']:>12.2f}"
                  f"{r['delta_affinity']:>9.2f}"
                  f"{r['wild_type']['selectivity']:>9.2f}"
                  f"{r['designed']['selectivity']:>9.2f}"
                  f"{r['delta_selectivity']:>9.2f}")

    out = root / "results" / "vina_crosscheck.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
