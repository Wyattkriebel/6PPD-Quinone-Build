"""Ligand construction must match the PubChem reference records."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from ppdq import ligand


def test_6ppdq_matches_pubchem():
    mol = ligand.build("6PPDQ")
    d = ligand.descriptors(mol)
    assert d["formula"] == "C18H22N2O2"
    assert abs(d["mw"] - 298.4) < 0.2
    assert ligand.REFERENCE["6PPDQ"]["cid"] == 154926030


def test_6ppd_parent_matches_pubchem():
    mol = ligand.build("6PPD")
    d = ligand.descriptors(mol)
    assert d["formula"] == "C18H24N2"
    assert ligand.REFERENCE["6PPD"]["cid"] == 13101


def test_formula_mismatch_is_rejected():
    """A drifted SMILES must fail loudly, not silently build the wrong thing."""
    bad = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    with pytest.raises(ligand.LigandError):
        ligand.validate(bad, "6PPDQ")


def test_quinone_carbonyls_present_only_in_the_quinone():
    """The two carbonyls are the entire basis of selectivity over 6PPD."""
    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["acceptor_quinone_O"])
    q = ligand.build("6PPDQ")
    p = ligand.build("6PPD")
    assert len(q.GetSubstructMatches(patt)) == 2
    assert len(p.GetSubstructMatches(patt)) == 0


def test_both_nh_donors_present():
    patt = Chem.MolFromSmarts(ligand.PHARMACOPHORE_SMARTS["donor_NH"])
    for name in ("6PPDQ", "6PPD"):
        mol = ligand.build(name)
        assert len(mol.GetSubstructMatches(patt)) == 2


def test_conformers_and_geometry():
    mol = ligand.build("6PPDQ")
    mol, records = ligand.generate_conformers(mol, n_confs=40, max_keep=8)
    assert 1 <= len(records) <= 8
    assert mol.GetNumConformers() == len(records)
    # Energies sorted ascending, lowest at zero relative energy.
    rel = [r["relative_energy"] for r in records]
    assert rel[0] == pytest.approx(0.0, abs=1e-6)
    assert all(b >= a - 1e-9 for a, b in zip(rel, rel[1:]))

    shape = ligand.shape_metrics(mol, conf_id=records[0]["conf_id"])
    assert 11.0 < shape["max_dimension_A"] < 15.0

    axis = ligand.quinone_dipole_axis(mol, conf_id=records[0]["conf_id"])
    assert axis["available"]
    # Across a six-membered ring the 1,4-oxygens are ~5-6 A apart.
    assert 4.5 < axis["o_o_distance_A"] < 6.0


def test_pharmacophore_feature_counts():
    mol = ligand.build("6PPDQ")
    mol, records = ligand.generate_conformers(mol, n_confs=30, max_keep=4)
    feats = ligand.pharmacophore(mol, conf_id=records[0]["conf_id"])
    counts: dict[str, int] = {}
    for f in feats:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    assert counts["acceptor_quinone_O"] == 2
    assert counts["donor_NH"] == 2
    assert counts["aromatic_ring"] == 1
    assert counts["quinone_ring"] == 1
    # Ring features must carry a plane normal for stacking geometry.
    ring = next(f for f in feats if f.kind == "quinone_ring")
    assert ring.normal is not None
    assert abs(np.linalg.norm(ring.normal) - 1.0) < 1e-6
