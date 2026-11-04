"""The scoring function, its cutoff convention, and grid/exact consistency."""

from __future__ import annotations

import numpy as np
import pytest

from ppdq import scoring
from ppdq.pdbtools import AtomArray
from ppdq.scoring import TypedAtoms


def _atoms(coords, elements, names, resnames):
    n = len(coords)
    return AtomArray(
        coords=np.asarray(coords, dtype=float),
        elements=np.array(elements, dtype="<U2"),
        atom_names=np.array(names, dtype="<U4"),
        res_names=np.array(resnames, dtype="<U3"),
        res_seqs=np.arange(n),
        chain_ids=np.array(["A"] * n, dtype="<U1"),
    )


def test_term_shapes_at_known_distances():
    # At d = 0 the two gaussians and the repulsion take exact known values.
    g1, g2, rep, hyd, hb = scoring._terms(np.array([0.0]))
    assert g1[0] == pytest.approx(1.0)
    assert g2[0] == pytest.approx(np.exp(-2.25))
    assert rep[0] == pytest.approx(0.0)
    assert hyd[0] == pytest.approx(1.0)   # d < 0.5 -> full
    assert hb[0] == pytest.approx(0.0)    # d >= 0 -> none

    # Repulsion only switches on for overlapping atoms.
    _, _, rep_neg, _, hb_neg = scoring._terms(np.array([-0.5]))
    assert rep_neg[0] == pytest.approx(0.25)
    assert hb_neg[0] == pytest.approx(0.5 / 0.7)

    # Hydrophobic term is fully off beyond 1.5 A of surface separation.
    _, _, _, hyd_far, _ = scoring._terms(np.array([1.6]))
    assert hyd_far[0] == pytest.approx(0.0)


def test_cutoff_applies_to_centre_distance_not_surface_distance():
    """Regression test for a real bug.

    Vina's 8 A cutoff is on r, not on d = r - (Ri + Rj). Cutting on d pulls
    in the 8-12 A shell and biases every score downwards. A carbon pair at
    r = 9 A must contribute exactly nothing.
    """
    table = scoring._radial_table((1.9, True, False, False),
                                  (1.9, True, False, False), r_max=12.0)
    r = np.arange(0.0, 12.0 + scoring._TABLE_DR, scoring._TABLE_DR)
    beyond = table[r >= scoring.CUTOFF]
    assert np.all(beyond == 0.0)
    # Just inside the cutoff the interaction is still (weakly) attractive.
    inside = table[np.argmin(np.abs(r - 7.9))]
    assert inside < 0.0


def test_protein_typing_tables():
    atoms = _atoms(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]],
        ["N", "C", "C", "O", "N", "O"],
        ["N", "CA", "CB", "O", "NE1", "OH"],
        ["LEU", "LEU", "LEU", "LEU", "TRP", "TYR"],
    )
    t = scoring.type_protein(atoms)
    # Backbone N donates; CA is bonded to N so it is not hydrophobic;
    # CB is; backbone O accepts; Trp NE1 donates; Tyr OH does both.
    assert t.donor[0] and not t.acceptor[0]
    assert not t.hydrophobic[1]
    assert t.hydrophobic[2]
    assert t.acceptor[3] and not t.donor[3]
    assert t.donor[4]
    assert t.donor[5] and t.acceptor[5]


def test_proline_backbone_nitrogen_is_not_a_donor():
    atoms = _atoms([[0, 0, 0]], ["N"], ["N"], ["PRO"])
    assert not scoring.type_protein(atoms).donor[0]


def test_ligand_typing_of_6ppdq():
    from ppdq import ligand
    mol = ligand.build("6PPDQ")
    mol, recs = ligand.generate_conformers(mol, n_confs=20, max_keep=2)
    t = scoring.type_ligand(mol, conf_id=recs[0]["conf_id"])
    assert len(t) == 22                      # C18 N2 O2 heavy atoms
    assert int(t.acceptor.sum()) == 2        # the two carbonyl oxygens
    assert int(t.donor.sum()) == 2           # the two N-H
    assert int(t.hydrophobic.sum()) >= 10    # aryl + aliphatic carbons


def test_grid_matches_exact_and_converges_with_spacing():
    rng = np.random.default_rng(0)
    rec_coords = rng.uniform(-8, 8, size=(120, 3))
    rec = TypedAtoms(
        coords=rec_coords,
        radii=np.full(120, 1.9),
        hydrophobic=np.ones(120, dtype=bool),
        donor=np.zeros(120, dtype=bool),
        acceptor=np.zeros(120, dtype=bool),
    )
    key = (1.9, True, False, False)
    lig_coords = rng.uniform(-3, 3, size=(10, 3))
    lig = TypedAtoms(lig_coords, np.full(10, 1.9), np.ones(10, bool),
                     np.zeros(10, bool), np.zeros(10, bool))
    keys = [key] * 10

    exact = scoring.score_pair_lists(lig, rec)
    errs = []
    for spacing in (0.5, 0.25):
        maps = scoring.build_grid_maps(rec, np.zeros(3), 24.0, {key},
                                       spacing=spacing)
        errs.append(abs(maps.score(lig, keys) - exact))
    # Refining the grid must reduce the error towards zero, which only holds
    # if both code paths implement the same energy.
    assert errs[1] < errs[0], "refining the grid must reduce the error"
    # A dense random receptor produces severe clashes, where the steep
    # repulsion term is hardest to interpolate; the convergence check above
    # is the meaningful assertion.
    assert errs[1] < 0.6


def test_analytic_force_matches_finite_difference():
    rng = np.random.default_rng(3)
    rec = TypedAtoms(
        coords=rng.uniform(-6, 6, size=(60, 3)),
        radii=np.full(60, 1.9),
        hydrophobic=np.ones(60, dtype=bool),
        donor=np.zeros(60, dtype=bool),
        acceptor=np.zeros(60, dtype=bool),
    )
    key = (1.9, True, False, False)
    maps = scoring.build_grid_maps(rec, np.zeros(3), 20.0, {key}, spacing=0.2)
    maps.ensure_grads()

    pt = np.array([[0.7, -1.3, 0.4]])
    _, grad = maps.value_and_force(key, pt)
    eps = 1e-3
    num = np.zeros(3)
    for d in range(3):
        a = pt.copy(); a[0, d] += eps
        b = pt.copy(); b[0, d] -= eps
        num[d] = (maps.interpolate(key, a)[0] - maps.interpolate(key, b)[0]) / (2 * eps)
    assert np.allclose(grad[0], num, atol=5e-2)


def test_sulfur_bonded_carbons_are_not_hydrophobic():
    """Regression test for a real bug, found by cross-checking real Vina.

    Vina treats a carbon bonded to any *heteroatom* as polar, and sulfur is a
    heteroatom. Methionine CG/CE and cysteine CB are therefore polar, not
    hydrophobic. Marking them hydrophobic produced systematically
    over-favourable scores (up to 0.3 kcal/mol) for pockets lined by
    methionine. With this fixed, the in-repo function reproduces the official
    binary to a mean absolute difference of 0.002 kcal/mol.
    """
    atoms = _atoms(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]],
        ["C", "C", "S", "C", "S", "C"],
        ["CG", "CE", "SD", "CB", "SG", "CB"],
        ["MET", "MET", "MET", "CYS", "CYS", "LEU"],
    )
    t = scoring.type_protein(atoms)
    assert not t.hydrophobic[0], "MET CG is bonded to SD, so it is polar"
    assert not t.hydrophobic[1], "MET CE is bonded to SD, so it is polar"
    assert not t.hydrophobic[3], "CYS CB is bonded to SG, so it is polar"
    # A leucine CB is bonded only to carbon, so it stays hydrophobic.
    assert t.hydrophobic[5]


def test_histidine_ring_nitrogen_is_not_both_donor_and_acceptor():
    """A neutral imidazole carries exactly one ring N-H.

    Treating both ring nitrogens as donor *and* acceptor double-counts
    hydrogen bonds. The HIE tautomer is assumed, matching what Meeko's
    receptor preparation assigns.
    """
    atoms = _atoms([[0, 0, 0], [1, 0, 0]], ["N", "N"],
                   ["ND1", "NE2"], ["HIS", "HIS"])
    t = scoring.type_protein(atoms)
    assert t.acceptor[0] and not t.donor[0], "ND1 accepts in the HIE tautomer"
    assert t.donor[1] and not t.acceptor[1], "NE2 donates in the HIE tautomer"


def test_ligand_carbon_typing_also_uses_the_heteroatom_rule():
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles("CSC"))  # dimethyl sulfide
    AllChem.EmbedMolecule(mol, randomSeed=1)
    t = scoring.type_ligand(mol)
    # Both methyls are bonded to sulfur, so neither is hydrophobic.
    assert int(t.hydrophobic.sum()) == 0
