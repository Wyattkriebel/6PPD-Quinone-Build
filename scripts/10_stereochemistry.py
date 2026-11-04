#!/usr/bin/env python3
"""Stage 10: does the stereocentre matter?

6PPD-quinone carries a stereocentre at the 4-methylpentan-2-yl CH, and
PubChem CID 154926030 does not specify it: commercial material and the
environmental contaminant are both **racemic**.

Everything earlier in this workflow built the ligand from a SMILES string
with no stereochemistry assigned, so ETKDG sampled both configurations and
the conformer ensembles were racemic mixtures (checked: 22 (S) + 18 (R) of
40 kept conformers). Docking a racemic ensemble reports the score of
whichever enantiomer fits best, which is not the same quantity as "the
affinity of 6PPD-quinone".

This matters quantitatively. If a pocket prefers one enantiomer, then only
about half the dissolved material is the good binder, which shifts an
apparent dissociation constant by a factor of ~2 (~0.4 kcal/mol) - the same
order as the design effect being chased. So the enantiomers are docked
separately here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from ppdq import dock, ligand, scoring
from ppdq import pdbtools as pt

# Same constitution as REFERENCE["6PPDQ"], with the centre pinned.
ENANTIOMER_SMILES = {
    "a": "CC(C)C[C@H](C)NC1=CC(=O)C(=CC1=O)NC2=CC=CC=C2",
    "b": "CC(C)C[C@@H](C)NC1=CC(=O)C(=CC1=O)NC2=CC=CC=C2",
}


def build_enantiomer(smiles: str):
    """Build one enantiomer and return (mol, CIP label)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SystemExit(f"could not parse {smiles}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centres = Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)
    if len(centres) != 1:
        raise SystemExit(f"expected one stereocentre, found {centres}")
    label = centres[0][1]
    mol = Chem.AddHs(mol)
    mol.SetProp("_Name", f"6PPDQ-({label})")
    # Constitution must still match the reference record.
    ligand.validate(mol, "6PPDQ")
    return mol, label


def conformers(mol, n_confs: int, max_keep: int):
    mol, recs = ligand.generate_conformers(mol, n_confs=n_confs,
                                           max_keep=max_keep)
    strain = {r["conf_id"]: r["relative_energy"] for r in recs}
    # Confirm the ensemble kept a single configuration.
    seen = set()
    for conf in mol.GetConformers():
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(m)
        cc = Chem.FindMolChiralCenters(m, useLegacyImplementation=False)
        seen.update(t for _, t in cc)
    return mol, strain, sorted(seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--n-starts", type=int, default=20)
    ap.add_argument("--n-confs", type=int, default=250)
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 2027, 90210])
    args = ap.parse_args()

    screen = json.loads(
        (args.root / "results" / "scaffold_screen" /
         "scaffold_screen.json").read_text()
    )
    centres = {s["pdb"]: s["pocket"]["centroid"]
               for s in screen["scaffolds"] if "pocket" in s}

    # Racemic reference ensemble, for comparison with the resolved ones.
    rac, rac_recs = ligand.generate_conformers(
        ligand.build("6PPDQ"), n_confs=args.n_confs, max_keep=40)
    rac_strain = {r["conf_id"]: r["relative_energy"] for r in rac_recs}

    enants = {}
    for key, smi in ENANTIOMER_SMILES.items():
        mol, label = build_enantiomer(smi)
        mol, strain, seen = conformers(mol, args.n_confs, 40)
        if seen != [label]:
            raise SystemExit(f"ensemble for ({label}) drifted: {seen}")
        enants[label] = {"mol": mol, "strain": strain,
                         "n_conformers": mol.GetNumConformers()}
        print(f"({label})-6PPD-quinone: {mol.GetNumConformers()} conformers, "
              f"single configuration confirmed")

    structures = []
    for sc in ("1RBP", "4IAW"):
        wt = args.root / "data" / "scaffolds" / f"{sc}_A.pdb"
        ds = args.root / "results" / "design" / f"{sc}_designed.pdb"
        if wt.exists():
            structures.append((f"{sc} wild type", sc, wt))
        if ds.exists():
            structures.append((f"{sc} designed", sc, ds))

    rows = []
    for label, sc, path in structures:
        atoms = pt.atom_array(path)
        receptor = scoring.type_protein(atoms)
        centre = np.array(centres[sc], dtype=float)
        edge = 21.0
        entry = {"structure": label, "scaffold": sc, "results": {}}
        print(f"\n=== {label} ===")
        for name, payload in list(enants.items()) + [
            ("racemic", {"mol": rac, "strain": rac_strain}),
        ]:
            best = []
            for seed in args.seeds:
                poses, _ = dock.dock(
                    payload["mol"], receptor,
                    dock.Box.cubic(centre, edge=edge),
                    conf_strain=payload["strain"],
                    n_starts=args.n_starts, seed=seed,
                )
                top = dock.finalize(poses, payload["mol"], receptor, max_out=3)
                best.append(top[0].affinity)
            entry["results"][name] = {
                "best": round(min(best), 2),
                "per_seed": [round(b, 2) for b in best],
            }
            print(f"  {name:>8}: " + "  ".join(f"{b:6.2f}" for b in best)
                  + f"   best {min(best):6.2f}")
        a, b = sorted(enants)
        sel = entry["results"][a]["best"] - entry["results"][b]["best"]
        entry["enantioselectivity"] = round(sel, 2)
        entry["preferred"] = a if sel < 0 else b
        print(f"  -> prefers ({entry['preferred']}) by "
              f"{abs(sel):.2f} kcal/mol")
        rows.append(entry)

    out = args.root / "results" / "stereochemistry.json"
    out.write_text(json.dumps({
        "stereocentre": "4-methylpentan-2-yl CH; unspecified in CID 154926030",
        "racemic_ensemble_note": "earlier stages used a racemic ensemble",
        "settings": {"n_starts": args.n_starts, "n_confs": args.n_confs,
                     "seeds": args.seeds},
        "structures": rows,
    }, indent=2))

    print("\n" + "=" * 72)
    a, b = sorted(enants)
    header = (f"{'structure':20}{'(' + a + ')':>10}{'(' + b + ')':>10}"
              f"{'racemic':>10}{'prefers':>14}")
    print(header)
    for r in rows:
        pref = f"({r['preferred']}) by {abs(r['enantioselectivity']):.2f}"
        print(f"{r['structure']:20}"
              f"{r['results'][a]['best']:>10.2f}"
              f"{r['results'][b]['best']:>10.2f}"
              f"{r['results']['racemic']['best']:>10.2f}"
              f"{pref:>14}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
