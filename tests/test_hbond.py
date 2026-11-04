"""Directional hydrogen-bond geometry: placement and angular scoring."""

from __future__ import annotations

import numpy as np
import pytest

from ppdq import hbond


def _amide():
    return {
        "CB": np.array([0.0, 0.0, 0.0]),
        "CG": np.array([1.52, 0.0, 0.0]),
        "OD1": np.array([2.13, 1.07, 0.0]),
        "ND2": np.array([2.13, -1.13, 0.0]),
    }


def test_amide_places_two_in_plane_hydrogens():
    hs = hbond.place_hydrogens("ASN", _amide())
    assert len(hs) == 2
    for h in hs:
        assert np.isclose(np.linalg.norm(h.position - h.donor), hbond.N_H,
                          atol=1e-6)
        assert abs(h.position[2]) < 1e-6      # amide group is planar
        assert not h.rotatable


def test_arginine_and_lysine_hydrogen_counts():
    arg = {"CD": np.array([0.0, 1.5, 0.0]), "NE": np.array([0.0, 0.0, 0.0]),
           "CZ": np.array([1.33, 0.0, 0.0]),
           "NH1": np.array([2.0, 1.15, 0.0]),
           "NH2": np.array([2.0, -1.15, 0.0])}
    hs = hbond.place_hydrogens("ARG", arg)
    assert {h.donor_name for h in hs} == {"NE", "NH1", "NH2"}
    assert len(hs) == 5          # one on NE, two on each terminal nitrogen

    lys = {"CD": np.array([0.0, 1.5, 0.0]), "CE": np.array([0.0, 0.0, 0.0]),
           "NZ": np.array([1.49, 0.0, 0.0])}
    assert len(hbond.place_hydrogens("LYS", lys)) == 3


def test_score_is_angular_not_just_distance():
    """The whole point: Vina's H-bond term cannot do this."""
    donor = np.zeros(3)
    h = np.array([hbond.N_H, 0.0, 0.0])

    linear = np.array([3.1, 0.0, 0.0])          # ~180 deg
    bent = np.array([1.6, 1.8, 0.0])            # ~108 deg, even closer

    assert hbond.hbond_score(donor, h, linear) == pytest.approx(1.0, abs=1e-3)
    # Closer in space but geometrically impossible: must score zero.
    assert np.linalg.norm(bent - h) < np.linalg.norm(linear - h)
    assert hbond.hbond_score(donor, h, bent) == 0.0


def test_score_decreases_as_angle_degrades():
    donor = np.zeros(3)
    h = np.array([hbond.N_H, 0.0, 0.0])
    scores = []
    for y in (0.0, 0.8, 1.3):
        acc = np.array([2.6, y, 0.0])
        scores.append(hbond.hbond_score(donor, h, acc))
    assert scores[0] > scores[1] > scores[2]


def test_score_zero_beyond_distance_cutoff():
    donor = np.zeros(3)
    h = np.array([hbond.N_H, 0.0, 0.0])
    far = np.array([hbond.N_H + hbond.H_A_MAX + 0.3, 0.0, 0.0])
    assert hbond.hbond_score(donor, h, far) == 0.0


def test_rotatable_hydroxyl_is_optimised_towards_an_acceptor():
    ser = {"CA": np.array([0.0, 1.5, 0.0]), "CB": np.zeros(3),
           "OG": np.array([1.43, 0.0, 0.0])}
    acc = np.array([ser["OG"] + np.array([1.4, 2.4, 0.0])])
    default = hbond.place_hydrogens("SER", ser)[0]
    tuned = hbond.place_hydrogens("SER", ser, acceptors=acc)[0]
    s_default = hbond.hbond_score(default.donor, default.position, acc[0])
    s_tuned = hbond.hbond_score(tuned.donor, tuned.position, acc[0])
    assert s_tuned > s_default
    assert tuned.rotatable


def test_side_chain_hbonds_assigns_each_acceptor_once():
    """Two carbonyls and one amide: the amide cannot satisfy both twice."""
    coords = _amide()
    nd2 = coords["ND2"]
    acceptors = np.array([nd2 + np.array([1.9, -1.9, 0.0]),
                          nd2 + np.array([1.9, -2.1, 0.3])])
    total, strong, contacts = hbond.side_chain_hbonds("ASN", coords, acceptors)
    assert len(contacts) <= 2
    assert len({c["acceptor"] for c in contacts}) == len(contacts)
    assert len({c["donor_atom"] for c in contacts}) == len(contacts)
    assert total >= 0.0
    assert strong <= len(contacts)


def test_no_acceptors_scores_zero():
    total, strong, contacts = hbond.side_chain_hbonds(
        "ASN", _amide(), np.zeros((0, 3)))
    assert (total, strong, contacts) == (0.0, 0, [])
