"""Ligand construction, validation and pharmacophore analysis for 6PPD-quinone.

The repository originally shipped only PubChem CID 13101 (6PPD, the parent
antioxidant). The toxicant of interest is its *para*-quinone oxidation
product, 6PPD-quinone (CID 154926030), which is what this module builds.
All reference values below were verified against the PubChem PUG-REST API.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdMolTransforms

RDLogger.DisableLog("rdApp.warning")

# --------------------------------------------------------------------------
# Reference identities (verified against PubChem PUG-REST, 2026-11-03)
# --------------------------------------------------------------------------

REFERENCE = {
    "6PPDQ": {
        "cid": 154926030,
        "smiles": "CC(C)CC(C)NC1=CC(=O)C(=CC1=O)NC2=CC=CC=C2",
        "formula": "C18H22N2O2",
        "mw": 298.4,
        "xlogp": 4.1,
        "iupac": "2-anilino-5-(4-methylpentan-2-ylamino)cyclohexa-2,5-diene-1,4-dione",
        "role": "target toxicant",
    },
    "6PPD": {
        "cid": 13101,
        "smiles": "CC(C)CC(C)NC1=CC=C(C=C1)NC2=CC=CC=C2",
        "formula": "C18H24N2",
        "mw": 268.4,
        "xlogp": 5.6,
        "iupac": "4-N-(4-methylpentan-2-yl)-1-N-phenylbenzene-1,4-diamine",
        "role": "parent antioxidant / selectivity counter-screen",
    },
}

# SMARTS definitions of the pharmacophore. Written explicitly rather than
# using the generic RDKit feature definitions so that the chemistry being
# targeted is auditable.
PHARMACOPHORE_SMARTS = {
    # The two quinone carbonyls. These are the strongest and most
    # distinctive recognition handles: 6PPD lacks them entirely, so they
    # are the basis for selectivity over the parent compound.
    "acceptor_quinone_O": "[OX1]=[CX3;R]",
    # Conjugated secondary arylamine N-H donors (one on each side).
    "donor_NH": "[NX3;H1;$(N-[#6;a]),$(N-[CX3]=[CX3])]",
    # Aromatic (aniline) ring - available for face-to-face stacking.
    "aromatic_ring": "c1ccccc1",
    # Quinone ring: cross-conjugated, planar, electron-poor; a good
    # partner for stacking against electron-rich Trp/Tyr faces.
    "quinone_ring": "[CX3]1=[CX3][CX3](=O)[CX3]=[CX3][CX3]1=O",
    # Branched aliphatic tail (4-methylpentan-2-yl) - pure hydrophobic bulk.
    "hydrophobic_tail": "[CH3][CH]([CH2][CH]([CH3])[CH3])",
}


@dataclasses.dataclass
class PharmacophoreFeature:
    kind: str
    atom_indices: tuple[int, ...]
    centroid: tuple[float, float, float]
    normal: tuple[float, float, float] | None = None

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return d


class LigandError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Construction and validation
# --------------------------------------------------------------------------

def build(name: str = "6PPDQ") -> Chem.Mol:
    """Build a sanitised, H-explicit molecule from the reference SMILES."""
    if name not in REFERENCE:
        raise LigandError(f"unknown ligand {name!r}; known: {sorted(REFERENCE)}")
    ref = REFERENCE[name]
    mol = Chem.MolFromSmiles(ref["smiles"])
    if mol is None:
        raise LigandError(f"RDKit could not parse SMILES for {name}")
    mol = Chem.AddHs(mol)
    mol.SetProp("_Name", name)
    mol.SetProp("pubchem_cid", str(ref["cid"]))
    mol.SetProp("iupac_name", ref["iupac"])
    validate(mol, name)
    return mol


def validate(mol: Chem.Mol, name: str) -> dict:
    """Check the built molecule against the PubChem reference record.

    Raises if the molecular formula disagrees, which would mean the SMILES
    in REFERENCE had drifted from the intended compound.
    """
    ref = REFERENCE[name]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mw = Descriptors.MolWt(mol)
    if formula != ref["formula"]:
        raise LigandError(
            f"{name}: formula mismatch, built {formula} but PubChem CID "
            f"{ref['cid']} is {ref['formula']}"
        )
    if abs(mw - ref["mw"]) > 0.2:
        raise LigandError(
            f"{name}: MW mismatch, built {mw:.2f} vs reference {ref['mw']}"
        )
    return {"formula": formula, "mw": mw, "cid": ref["cid"]}


def descriptors(mol: Chem.Mol) -> dict:
    """Physicochemical descriptors relevant to designing a binding pocket.

    The van der Waals volume needs 3D coordinates, so a throwaway conformer
    is embedded if the molecule does not carry one yet.
    """
    heavy = Chem.RemoveHs(mol)
    if mol.GetNumConformers() == 0:
        mol = Chem.Mol(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xC0FFEE
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise LigandError("could not embed a conformer for volume")
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(Descriptors.MolWt(mol), 2),
        "heavy_atoms": heavy.GetNumAtoms(),
        "clogp": round(Descriptors.MolLogP(mol), 2),
        "tpsa": round(Descriptors.TPSA(mol), 2),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "fraction_csp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
        "vdw_volume_A3": round(AllChem.ComputeMolVolume(mol), 1),
    }


# --------------------------------------------------------------------------
# Conformer ensemble
# --------------------------------------------------------------------------

def generate_conformers(
    mol: Chem.Mol,
    n_confs: int = 300,
    prune_rms: float = 0.5,
    seed: int = 0xC0FFEE,
    max_keep: int = 60,
    energy_window: float = 12.0,
) -> tuple[Chem.Mol, list[dict]]:
    """Embed a diverse conformer ensemble and relax it with MMFF94s.

    Returns the molecule (conformers attached) plus per-conformer records
    sorted by energy. Rigid-body docking of a diverse ensemble is used in
    place of torsion-tree flexible docking; with 5 rotatable bonds this
    covers the accessible conformational space well.
    """
    mol = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune_rms
    params.useSmallRingTorsions = True
    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    if not cids:
        raise LigandError("conformer embedding produced no structures")

    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is None:
        raise LigandError("MMFF94s parameters unavailable for this molecule")

    energies: list[tuple[int, float]] = []
    for cid in cids:
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=int(cid))
        ff.Minimize(maxIts=2000)
        energies.append((int(cid), float(ff.CalcEnergy())))

    energies.sort(key=lambda t: t[1])
    e_min = energies[0][1]

    # Keep a low-energy, RMSD-diverse subset.
    kept: list[tuple[int, float]] = []
    heavy = Chem.RemoveHs(mol)
    for cid, e in energies:
        if e - e_min > energy_window or len(kept) >= max_keep:
            continue
        redundant = False
        for kcid, _ in kept:
            rms = AllChem.GetBestRMS(heavy, heavy, prbId=cid, refId=kcid)
            if rms < prune_rms:
                redundant = True
                break
        if not redundant:
            kept.append((cid, e))

    keep_ids = {cid for cid, _ in kept}
    for conf in list(mol.GetConformers()):
        if conf.GetId() not in keep_ids:
            mol.RemoveConformer(conf.GetId())

    records = [
        {
            "conf_id": cid,
            "mmff94s_energy": round(e, 3),
            "relative_energy": round(e - e_min, 3),
        }
        for cid, e in kept
    ]
    return mol, records


# --------------------------------------------------------------------------
# Geometry / pharmacophore
# --------------------------------------------------------------------------

def _plane_normal(coords: np.ndarray) -> np.ndarray:
    centred = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centred)
    return vt[2] / np.linalg.norm(vt[2])


def pharmacophore(mol: Chem.Mol, conf_id: int = 0) -> list[PharmacophoreFeature]:
    """Locate recognition features on a specific conformer."""
    conf = mol.GetConformer(conf_id)
    pos = np.array(conf.GetPositions())
    feats: list[PharmacophoreFeature] = []
    for kind, smarts in PHARMACOPHORE_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            raise LigandError(f"bad SMARTS for {kind}: {smarts}")
        for match in mol.GetSubstructMatches(patt, uniquify=True):
            coords = pos[list(match)]
            normal = None
            if len(match) >= 5 and ("ring" in kind):
                normal = tuple(float(x) for x in _plane_normal(coords))
            feats.append(
                PharmacophoreFeature(
                    kind=kind,
                    atom_indices=tuple(int(i) for i in match),
                    centroid=tuple(float(x) for x in coords.mean(axis=0)),
                    normal=normal,
                )
            )
    return feats


def shape_metrics(mol: Chem.Mol, conf_id: int = 0) -> dict:
    """Principal-axis dimensions of a conformer - sets the pocket size target."""
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    pos = np.array(mol.GetConformer(conf_id).GetPositions())[heavy_idx]
    centred = pos - pos.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt.T
    extents = proj.max(axis=0) - proj.min(axis=0)
    rg = float(np.sqrt((centred**2).sum(axis=1).mean()))
    return {
        "principal_extents_A": [round(float(x), 2) for x in extents],
        "radius_of_gyration_A": round(rg, 2),
        "max_dimension_A": round(float(np.linalg.norm(
            pos[:, None, :] - pos[None, :, :], axis=-1).max()), 2),
    }


def quinone_dipole_axis(mol: Chem.Mol, conf_id: int = 0) -> dict:
    """Vector between the two quinone oxygens.

    The O=C...C=O axis is the defining geometric feature of the toxicant and
    the handle a designed pocket must read in order to discriminate 6PPD-Q
    from 6PPD (which has H-N in those positions and no carbonyls).
    """
    patt = Chem.MolFromSmarts(PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    matches = mol.GetSubstructMatches(patt)
    if len(matches) != 2:
        return {"available": False, "n_carbonyls": len(matches)}
    pos = np.array(mol.GetConformer(conf_id).GetPositions())
    o1 = pos[matches[0][0]]
    o2 = pos[matches[1][0]]
    return {
        "available": True,
        "o_o_distance_A": round(float(np.linalg.norm(o1 - o2)), 2),
        "o1": [round(float(x), 3) for x in o1],
        "o2": [round(float(x), 3) for x in o2],
    }


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def write_sdf(mol: Chem.Mol, path: Path, records: list[dict] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    by_id = {r["conf_id"]: r for r in (records or [])}
    for conf in mol.GetConformers():
        cid = conf.GetId()
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(conf, assignId=True)
        if cid in by_id:
            m.SetProp("mmff94s_energy", str(by_id[cid]["mmff94s_energy"]))
            m.SetProp("relative_energy", str(by_id[cid]["relative_energy"]))
        m.SetProp("conf_id", str(cid))
        writer.write(m)
    writer.close()


def write_pdb(mol: Chem.Mol, path: Path, conf_id: int = 0, resname: str = "PDQ") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    block = Chem.MolToPDBBlock(mol, confId=conf_id, flavor=4)
    # RDKit writes UNL; relabel so downstream tooling can find the ligand.
    block = block.replace("UNL", resname)
    path.write_text(block)
