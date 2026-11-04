"""Directional hydrogen bonds: explicit hydrogen placement and geometric scoring.

Why this module exists
----------------------
The Vina scoring function's hydrogen-bond term is a function of **distance
only**. It has no angular dependence, so optimising it cannot produce
directional recognition, no matter how exactly it is reproduced. The first
design round in this repository inherited that blindness and compounded it by
counting "hydrogen bonds" as any donor heavy atom 2.5-3.5 A from an acceptor.
Auditing the result with real geometry refuted almost all of them: the
designed Asn73 of 1RBP sat at D-H...O angles of 48 and 94 degrees.

To design carbonyl recognition the geometry has to be *in the objective*, so
this module places polar hydrogens on candidate side chains and scores
hydrogen bonds on distance **and** angle.

Hydrogen placement
------------------
For planar donors the hydrogen positions follow from the heavy atoms and are
not adjustable: amide NH2, guanidinium NH/NH2, indole NH and imidazole NH all
lie in their group's plane. For rotatable donors - hydroxyls and the lysine
ammonium - the hydrogen position is a free torsion, so it is *optimised*
towards the best available acceptor, which is what the real side chain does.
"""

from __future__ import annotations

import dataclasses

import numpy as np

# Idealised bond lengths (A) and angles (degrees).
N_H = 1.01
O_H = 0.96
S_H = 1.34
C_O_H = 108.0

# Geometric hydrogen-bond criteria. The distance taper acts on H...acceptor
# and the angular taper on donor-H...acceptor; both are conventional.
H_A_IDEAL = 2.1
H_A_MAX = 2.6
ANGLE_MIN = 110.0
ANGLE_IDEAL = 155.0

# Donors whose hydrogens are fixed by the heavy-atom geometry.
PLANAR_AMIDE = {("ASN", "ND2"), ("GLN", "NE2")}
PLANAR_SINGLE_H = {           # one in-plane H, bisecting the two neighbours
    ("TRP", "NE1"), ("HIS", "ND1"), ("HIS", "NE2"), ("ARG", "NE"),
}
PLANAR_GUANIDINIUM = {("ARG", "NH1"), ("ARG", "NH2")}
ROTATABLE_HYDROXYL = {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")}
ROTATABLE_AMMONIUM = {("LYS", "NZ")}

# Heavy-atom neighbours needed to define each donor's local frame.
DONOR_FRAME = {
    ("ASN", "ND2"): ("CG", "OD1"),
    ("GLN", "NE2"): ("CD", "OE1"),
    ("TRP", "NE1"): ("CD1", "CE2"),
    ("HIS", "ND1"): ("CG", "CE1"),
    ("HIS", "NE2"): ("CD2", "CE1"),
    ("ARG", "NE"): ("CD", "CZ"),
    ("ARG", "NH1"): ("CZ", "NE"),
    ("ARG", "NH2"): ("CZ", "NE"),
    ("SER", "OG"): ("CB", "CA"),
    ("THR", "OG1"): ("CB", "CA"),
    ("TYR", "OH"): ("CZ", "CE1"),
    ("LYS", "NZ"): ("CE", "CD"),
}

ALL_DONORS = (PLANAR_AMIDE | PLANAR_SINGLE_H | PLANAR_GUANIDINIUM
              | ROTATABLE_HYDROXYL | ROTATABLE_AMMONIUM)


@dataclasses.dataclass
class Hydrogen:
    donor_name: str
    donor: np.ndarray
    position: np.ndarray
    rotatable: bool


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _rotate_about(axis_point: np.ndarray, axis_dir: np.ndarray,
                  point: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of ``point`` about an axis."""
    k = _unit(axis_dir)
    v = point - axis_point
    return (axis_point + v * np.cos(angle_rad)
            + np.cross(k, v) * np.sin(angle_rad)
            + k * np.dot(k, v) * (1 - np.cos(angle_rad)))


def place_hydrogens(
    resname: str,
    coords: dict[str, np.ndarray],
    acceptors: np.ndarray | None = None,
) -> list[Hydrogen]:
    """Place polar hydrogens on one side chain.

    ``coords`` maps atom name to position. Rotatable donors are oriented
    towards the nearest supplied acceptor, since that is the arrangement the
    real side chain would adopt; with no acceptors given they keep a default
    staggered torsion.
    """
    out: list[Hydrogen] = []
    for (rn, atom), frame in DONOR_FRAME.items():
        if rn != resname or atom not in coords:
            continue
        a, b = frame
        if a not in coords or b not in coords:
            continue
        d = coords[atom]
        bond = O_H if atom.startswith("O") else N_H

        key = (rn, atom)
        if key in PLANAR_SINGLE_H:
            # One hydrogen opposite the bisector of the two heavy neighbours.
            direction = -_unit(_unit(coords[a] - d) + _unit(coords[b] - d))
            out.append(Hydrogen(atom, d, d + direction * bond, False))

        elif key in PLANAR_AMIDE or key in PLANAR_GUANIDINIUM:
            # Two hydrogens in the group plane, +/-120 deg from the C-N bond.
            to_c = _unit(coords[a] - d)
            normal = _unit(np.cross(coords[a] - d, coords[b] - coords[a]))
            in_plane = _unit(np.cross(normal, to_c))
            for sign in (+1.0, -1.0):
                direction = (-to_c * np.cos(np.radians(60.0))
                             + sign * in_plane * np.sin(np.radians(60.0)))
                out.append(Hydrogen(atom, d, d + _unit(direction) * bond,
                                    False))

        elif key in ROTATABLE_HYDROXYL or key in ROTATABLE_AMMONIUM:
            parent = coords[a]
            ref = coords[b]
            axis = d - parent
            # Build one hydrogen at the correct bond angle, then spin it about
            # the parent-donor axis to the best orientation.
            perp = _unit(np.cross(axis, ref - parent))
            if np.linalg.norm(perp) < 1e-6:
                perp = _unit(np.cross(axis, np.array([1.0, 0.0, 0.0])))
            ang = np.radians(180.0 - C_O_H)
            start = d + (_unit(axis) * np.cos(ang)
                         + perp * np.sin(ang)) * bond
            n_h = 3 if key in ROTATABLE_AMMONIUM else 1
            best = start
            if acceptors is not None and len(acceptors):
                best_score = -1.0
                for step in range(24):
                    cand = _rotate_about(d, axis, start,
                                         2 * np.pi * step / 24)
                    sc = max(hbond_score(d, cand, acc) for acc in acceptors)
                    if sc > best_score:
                        best_score, best = sc, cand
            out.append(Hydrogen(atom, d, best, True))
            if n_h == 3:
                for extra in (2 * np.pi / 3, 4 * np.pi / 3):
                    out.append(Hydrogen(
                        atom, d, _rotate_about(d, axis, best, extra), True))
    return out


def hbond_score(donor: np.ndarray, hydrogen: np.ndarray,
                acceptor: np.ndarray) -> float:
    """Geometric hydrogen-bond quality in [0, 1].

    Zero unless the hydrogen is close to the acceptor *and* the
    donor-H...acceptor angle is roughly linear. This is the term the Vina
    function lacks.
    """
    d_ha = float(np.linalg.norm(acceptor - hydrogen))
    if d_ha > H_A_MAX:
        return 0.0
    v1 = donor - hydrogen
    v2 = acceptor - hydrogen
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12
    angle = float(np.degrees(np.arccos(
        np.clip(float(np.dot(v1, v2)) / denom, -1.0, 1.0))))
    if angle < ANGLE_MIN:
        return 0.0

    dist_term = 1.0 if d_ha <= H_A_IDEAL else (
        (H_A_MAX - d_ha) / (H_A_MAX - H_A_IDEAL))
    ang_term = 1.0 if angle >= ANGLE_IDEAL else (
        (angle - ANGLE_MIN) / (ANGLE_IDEAL - ANGLE_MIN))
    return float(max(0.0, min(1.0, dist_term)) * max(0.0, min(1.0, ang_term)))


def side_chain_hbonds(
    resname: str,
    coords: dict[str, np.ndarray],
    acceptors: np.ndarray,
) -> tuple[float, int, list[dict]]:
    """Total directional H-bond score a side chain makes to given acceptors.

    Returns (summed score, count above 0.5, per-contact detail). Each
    acceptor can be satisfied once; each donor heavy atom donates once.
    """
    if not len(acceptors):
        return 0.0, 0, []
    hydrogens = place_hydrogens(resname, coords, acceptors=acceptors)
    if not hydrogens:
        return 0.0, 0, []

    contacts = []
    for ai, acc in enumerate(acceptors):
        for h in hydrogens:
            sc = hbond_score(h.donor, h.position, acc)
            if sc > 0.0:
                contacts.append({
                    "acceptor": int(ai),
                    "donor_atom": h.donor_name,
                    "score": round(sc, 3),
                    "h_distance_A": round(
                        float(np.linalg.norm(acc - h.position)), 2),
                    "rotatable": h.rotatable,
                })

    # Greedy one-to-one assignment, best contacts first.
    contacts.sort(key=lambda c: -c["score"])
    used_acc: set[int] = set()
    used_donor: set[str] = set()
    kept = []
    for c in contacts:
        if c["acceptor"] in used_acc or c["donor_atom"] in used_donor:
            continue
        used_acc.add(c["acceptor"])
        used_donor.add(c["donor_atom"])
        kept.append(c)
    total = float(sum(c["score"] for c in kept))
    strong = sum(1 for c in kept if c["score"] >= 0.5)
    return total, strong, kept


def protein_hbond_score(
    atoms,
    acceptors: np.ndarray,
    cutoff: float = 7.0,
) -> tuple[float, int, list[dict]]:
    """Total directional H-bond score from a whole protein to given acceptors.

    Places polar hydrogens on every donor side chain within ``cutoff`` of an
    acceptor and scores the geometry. Used to rescore docked poses: Vina's own
    hydrogen-bond term has no angular dependence, so pose *ranking* is blind to
    whether a donor points at the carbonyl, which is why a pose that can be
    recognised loses to one that cannot.
    """
    if not len(acceptors):
        return 0.0, 0, []

    from scipy.spatial import cKDTree
    tree = cKDTree(acceptors)

    # Group atoms by residue, keeping only residues near an acceptor.
    residues: dict[tuple, dict[str, np.ndarray]] = {}
    names: dict[tuple, str] = {}
    near = tree.query_ball_point(atoms.coords, cutoff)
    for i, hits in enumerate(near):
        key = (str(atoms.chain_ids[i]), int(atoms.res_seqs[i]))
        if hits:
            names[key] = str(atoms.res_names[i])
    for i in range(len(atoms)):
        key = (str(atoms.chain_ids[i]), int(atoms.res_seqs[i]))
        if key in names:
            residues.setdefault(key, {})[str(atoms.atom_names[i])] = \
                atoms.coords[i]

    contacts: list[dict] = []
    for key, coords in residues.items():
        resname = names[key]
        if not any((resname, a) in ALL_DONORS for a in coords):
            continue
        score, strong, found = side_chain_hbonds(resname, coords, acceptors)
        for c in found:
            c = dict(c)
            c["residue"] = f"{resname}{key[1]}"
            contacts.append(c)

    # One hydrogen bond per acceptor: take the best donor for each.
    contacts.sort(key=lambda c: -c["score"])
    seen: set[int] = set()
    kept = []
    for c in contacts:
        if c["acceptor"] in seen:
            continue
        seen.add(c["acceptor"])
        kept.append(c)
    total = float(sum(c["score"] for c in kept))
    strong = sum(1 for c in kept if c["score"] >= 0.5)
    return total, strong, kept
