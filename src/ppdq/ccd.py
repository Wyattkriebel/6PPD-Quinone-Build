"""Build RDKit molecules for PDB chemical components from the RCSB CCD.

Using the Chemical Component Dictionary gives authoritative element,
connectivity and bond-order information *plus* the canonical atom names, so
crystallographic ligand coordinates can be read straight out of a PDB file
by atom name - no substructure guessing, no SMILES recalled from memory.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem
from rdkit.Chem import AllChem

CCD_URL = "https://files.rcsb.org/ligands/download/{code}.cif"

_BOND_ORDERS = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "QUAD": Chem.BondType.QUADRUPLE,
    "AROM": Chem.BondType.AROMATIC,
}


def fetch_cif(code: str, dest_dir: Path, timeout: float = 30.0) -> Path:
    code = code.upper()
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{code}.cif"
    if path.exists() and path.stat().st_size > 0:
        return path
    req = urllib.request.Request(
        CCD_URL.format(code=code), headers={"User-Agent": "ppdq-workflow/0.1"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        path.write_bytes(resp.read())
    return path


def _as_list(d, key) -> list[str]:
    if key not in d:
        return []
    v = d[key]
    return list(v) if isinstance(v, list) else [v]


def build_component(cif_path: Path, keep_hydrogens: bool = False):
    """Return (mol, atom_names) for a CCD component.

    ``atom_names[i]`` is the PDB atom name of molecule atom ``i``, which is
    what lets crystal coordinates be matched reliably.
    """
    d = MMCIF2Dict(str(cif_path))

    ids = _as_list(d, "_chem_comp_atom.atom_id")
    syms = _as_list(d, "_chem_comp_atom.type_symbol")
    charges = _as_list(d, "_chem_comp_atom.charge")
    if not ids:
        raise ValueError(f"{cif_path}: no _chem_comp_atom records")

    keep: list[int] = []
    for i, s in enumerate(syms):
        if s.upper() == "H" and not keep_hydrogens:
            continue
        keep.append(i)

    rw = Chem.RWMol()
    index_of: dict[str, int] = {}
    names: list[str] = []
    for i in keep:
        atom = Chem.Atom(syms[i].capitalize())
        try:
            atom.SetFormalCharge(int(float(charges[i])))
        except (ValueError, IndexError):
            pass
        idx = rw.AddAtom(atom)
        index_of[ids[i]] = idx
        names.append(ids[i])

    b1 = _as_list(d, "_chem_comp_bond.atom_id_1")
    b2 = _as_list(d, "_chem_comp_bond.atom_id_2")
    orders = _as_list(d, "_chem_comp_bond.value_order")
    for a, b, o in zip(b1, b2, orders):
        if a not in index_of or b not in index_of:
            continue  # bond to a hydrogen we dropped
        rw.AddBond(index_of[a], index_of[b], _BOND_ORDERS.get(o.upper(),
                                                              Chem.BondType.SINGLE))

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol.SetProp("_Name", cif_path.stem)
    return mol, names


def crystal_coords(pdb_path: Path, resname: str, atom_names: list[str]) -> np.ndarray:
    """Crystal coordinates for a hetero-compound, ordered to match a CCD mol.

    Returns an (N, 3) array; rows for atoms absent from the model are NaN.
    """
    from .pdbtools import load

    structure = load(pdb_path)
    model = next(structure.get_models())
    target = resname.strip().upper()
    for chain in model:
        for residue in chain:
            if residue.get_resname().strip().upper() != target:
                continue
            found = {a.get_name().strip(): a.get_coord() for a in residue
                     if a.element != "H"}
            if len(found) < 0.6 * len(atom_names):
                continue
            out = np.full((len(atom_names), 3), np.nan)
            for i, nm in enumerate(atom_names):
                if nm in found:
                    out[i] = found[nm]
            return out
    raise ValueError(f"{pdb_path}: no residue named {resname}")


def embed_ensemble(mol: Chem.Mol, n_confs: int = 120, prune_rms: float = 0.6,
                   seed: int = 0xBEEF, max_keep: int = 40):
    """Conformer ensemble for a CCD-derived molecule (used for re-docking)."""
    mol = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune_rms
    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    if not cids:
        params.useRandomCoords = True
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    if not cids:
        raise ValueError("could not embed conformers")
    energies: list[tuple[int, float]] = []
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    for cid in cids:
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=int(cid))
            ff.Minimize(maxIts=1000)
            energies.append((int(cid), float(ff.CalcEnergy())))
        else:
            energies.append((int(cid), 0.0))
    energies.sort(key=lambda t: t[1])
    e0 = energies[0][1]
    keep = [(c, e) for c, e in energies[:max_keep]]
    keep_ids = {c for c, _ in keep}
    for conf in list(mol.GetConformers()):
        if conf.GetId() not in keep_ids:
            mol.RemoveConformer(conf.GetId())
    strain = {c: e - e0 for c, e in keep}
    return mol, strain
