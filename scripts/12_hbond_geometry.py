#!/usr/bin/env python3
"""Stage 12: audit the hydrogen bonds with real geometry, not just distance.

Every hydrogen-bond count reported by this workflow so far used a
**heavy-atom distance window only** (2.5-3.5 A, donor to acceptor). That is a
weak criterion: a nitrogen 3.3 A from a carbonyl oxygen with its N-H pointing
the wrong way is not a hydrogen bond, and the design objective rewarded
exactly that count.

Meeko's receptor preparation places polar hydrogens explicitly (PDBQT type
HD), so the real donor-H...acceptor geometry is available. This stage
recomputes the counts with an angular criterion and reports how many of the
claimed hydrogen bonds survive.

Criteria used here (conventional for structural work):
    H...acceptor distance   <= 2.5 A
    donor-H...acceptor angle >= 120 degrees
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import design, ligand

H_DIST_MAX = 2.5
DHA_ANGLE_MIN = 120.0

# Whether a failing angle is conclusive depends on the donor. Amide,
# guanidinium, indole and imidazole N-H positions are fixed by planarity, so a
# bad angle there is a real verdict. Hydroxyl and ammonium hydrogens rotate
# freely, so a single placed position says nothing - those are reported as
# inconclusive rather than failed.
FIXED_DONORS = {
    ("", "N"), ("ASN", "ND2"), ("GLN", "NE2"), ("ARG", "NE"),
    ("ARG", "NH1"), ("ARG", "NH2"), ("TRP", "NE1"),
    ("HIS", "ND1"), ("HIS", "NE2"),
}
ROTATABLE_DONORS = {
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("LYS", "NZ"),
    ("CYS", "SG"),
}


def donor_geometry_is_fixed(resname: str, atom: str) -> bool:
    if atom == "N":
        return True
    if (resname, atom) in ROTATABLE_DONORS:
        return False
    return (resname, atom) in FIXED_DONORS


def read_pdbqt(path: Path):
    """Return (records, polar_hydrogens) from a PDBQT receptor file."""
    recs = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        recs.append({
            "name": line[12:16].strip(),
            "resname": line[17:20].strip(),
            "resseq": int(line[22:26]),
            "xyz": np.array([float(line[30:38]), float(line[38:46]),
                             float(line[46:54])]),
            "type": line[77:].strip(),
        })
    return recs


def pair_hydrogens(recs):
    """Attach each polar hydrogen (type HD) to its nearest N/O/S parent."""
    heavy = [r for r in recs if r["type"] not in ("HD", "H")]
    polar_h = [r for r in recs if r["type"] == "HD"]
    donors = []
    for h in polar_h:
        cands = [r for r in heavy if r["type"][0] in ("N", "O", "S")]
        if not cands:
            continue
        d = [float(np.linalg.norm(h["xyz"] - r["xyz"])) for r in cands]
        j = int(np.argmin(d))
        if d[j] <= 1.3:
            donors.append({"donor": cands[j], "h": h, "dh": d[j]})
    return donors


def angle(a, b, c) -> float:
    v1, v2 = a - b, c - b
    cosang = float(np.dot(v1, v2) /
                   ((np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


def audit(receptor_pdbqt: Path, pose_sdf: Path) -> dict:
    recs = read_pdbqt(receptor_pdbqt)
    donors = pair_hydrogens(recs)

    poses = [m for m in Chem.SDMolSupplier(str(pose_sdf), removeHs=False)
             if m is not None]
    if not poses:
        raise SystemExit(f"no poses in {pose_sdf}")
    pose = poses[0]
    coords = np.array(pose.GetConformer().GetPositions())

    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    o_idx = [m[0] for m in pose.GetSubstructMatches(patt)]
    acceptors = coords[o_idx]

    distance_only = 0
    geometric = []
    for ai, acc in enumerate(acceptors):
        for rec in donors:
            d_heavy = float(np.linalg.norm(rec["donor"]["xyz"] - acc))
            if design.HBOND_MIN <= d_heavy <= design.HBOND_MAX:
                distance_only += 1
                d_h = float(np.linalg.norm(rec["h"]["xyz"] - acc))
                ang = angle(rec["donor"]["xyz"], rec["h"]["xyz"], acc)
                ok = d_h <= H_DIST_MAX and ang >= DHA_ANGLE_MIN
                fixed = donor_geometry_is_fixed(rec["donor"]["resname"],
                                                rec["donor"]["name"])
                geometric.append({
                    "carbonyl": ai + 1,
                    "donor": f"{rec['donor']['resname']}"
                             f"{rec['donor']['resseq']}:{rec['donor']['name']}",
                    "heavy_distance_A": round(d_heavy, 2),
                    "h_distance_A": round(d_h, 2),
                    "dha_angle_deg": round(ang, 1),
                    "passes_geometry": bool(ok),
                    "donor_h_fixed": bool(fixed),
                    "verdict": ("hydrogen bond" if ok else
                                "not a hydrogen bond" if fixed else
                                "inconclusive (rotatable donor)"),
                })
    survived = [g for g in geometric if g["passes_geometry"]]
    refuted = [g for g in geometric
               if not g["passes_geometry"] and g["donor_h_fixed"]]
    unclear = [g for g in geometric
               if not g["passes_geometry"] and not g["donor_h_fixed"]]
    return {
        "receptor": receptor_pdbqt.name,
        "pose": pose_sdf.name,
        "n_distance_only": distance_only,
        "n_passing_geometry": len(survived),
        "n_refuted_fixed_donor": len(refuted),
        "n_inconclusive_rotatable": len(unclear),
        "contacts": geometric,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()

    work = args.root / "results" / "vina_xval"
    design_dir = args.root / "results" / "design"
    cases = []
    for sc in ("1RBP", "4IAW"):
        for which, stem in (("wild type", "wt"), ("designed", "designed")):
            rec = work / f"{sc}_{stem}.pdbqt"
            pose = design_dir / f"{sc}_{stem}_6PPDQ.sdf"
            if rec.exists() and pose.exists():
                cases.append((f"{sc} {which}", rec, pose))

    if not cases:
        raise SystemExit("no receptor PDBQT / pose pairs found; run stage 9 first")

    rows = []
    print(f"{'structure':20}{'distance-only':>15}{'real H-bonds':>14}"
          f"{'refuted':>9}{'unclear':>9}")
    for label, rec, pose in cases:
        r = audit(rec, pose)
        r["structure"] = label
        rows.append(r)
        print(f"{label:20}{r['n_distance_only']:>15}"
              f"{r['n_passing_geometry']:>14}"
              f"{r['n_refuted_fixed_donor']:>9}"
              f"{r['n_inconclusive_rotatable']:>9}")
        for c in r["contacts"]:
            flag = ("ok  " if c["passes_geometry"]
                    else "FAIL" if c["donor_h_fixed"] else "????")
            print(f"    {flag} {c['donor']:>18} -> carbonyl {c['carbonyl']}: "
                  f"heavy {c['heavy_distance_A']:.2f} A, "
                  f"H...O {c['h_distance_A']:.2f} A, "
                  f"D-H...O {c['dha_angle_deg']:.1f} deg")

    out = args.root / "results" / "hbond_geometry.json"
    out.write_text(json.dumps({
        "criteria": {"h_acceptor_max_A": H_DIST_MAX,
                     "dha_angle_min_deg": DHA_ANGLE_MIN,
                     "distance_only_window_A": [design.HBOND_MIN,
                                                design.HBOND_MAX]},
        "cases": rows,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
