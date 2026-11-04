"""Ensemble rigid-body docking: Monte Carlo + L-BFGS over precomputed grids.

Rather than implementing a torsion-tree search, conformational freedom is
supplied by the MMFF94s conformer ensemble from :mod:`ppdq.ligand` and each
member is docked as a rigid body (6 degrees of freedom). For a ligand with
six rotatable bonds this covers the accessible space well, and it keeps the
search code small enough to audit.

The engine is validated by re-docking crystallographic ligands back into
their own structures (see ``scripts/02_validate_docking.py``).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from rdkit import Chem

from scipy.spatial.transform import Rotation

from . import scoring
from .pdbtools import AtomArray, atom_array
from .scoring import GridMaps, TypedAtoms


STRAIN_WEIGHT = 0.25  # kcal/mol of binding penalty per kcal/mol of MMFF strain


@dataclasses.dataclass
class Pose:
    coords: np.ndarray        # (N_heavy, 3)
    score: float              # grid score (kcal/mol-like Vina units)
    conf_id: int
    strain: float = 0.0       # MMFF94s energy above the global minimum
    exact: float | None = None  # exact (non-interpolated) rescore

    @property
    def affinity(self) -> float:
        """Best available intermolecular score: exact if computed, else grid."""
        return self.score if self.exact is None else self.exact

    @property
    def total(self) -> float:
        """Score plus a conservative conformer-strain contribution."""
        return self.affinity + STRAIN_WEIGHT * self.strain


@dataclasses.dataclass
class Box:
    centre: np.ndarray
    size: tuple[float, float, float]

    @staticmethod
    def around(points: np.ndarray, margin: float = 6.0) -> "Box":
        lo = points.min(axis=0) - margin
        hi = points.max(axis=0) + margin
        return Box(centre=(lo + hi) / 2.0, size=tuple(hi - lo))

    @staticmethod
    def cubic(centre, edge: float = 22.0) -> "Box":
        return Box(centre=np.asarray(centre, dtype=float), size=(edge, edge, edge))


def prepare_receptor(pdb_path: Path, chain_id: str | None = None) -> TypedAtoms:
    return scoring.type_protein(atom_array(pdb_path, chain_id))


# --------------------------------------------------------------------------
# Pose search
# --------------------------------------------------------------------------

def _group_keys(key_list: list[tuple]) -> dict[tuple, list[int]]:
    groups: dict[tuple, list[int]] = {}
    for i, k in enumerate(key_list):
        groups.setdefault(k, []).append(i)
    return groups


def _energy_and_derivs(
    base: np.ndarray,
    rot: Rotation,
    trans: np.ndarray,
    key_groups: dict[tuple, list[int]],
    maps: GridMaps,
    want_derivs: bool = True,
):
    """Batched rigid-body energy, force and torque.

    ``base`` is the centred conformer (N, 3); ``rot`` and ``trans`` describe B
    poses. Returns energies (B,) and, optionally, the translational gradient
    (B, 3) and torque (B, 3).
    """
    b = len(trans)
    n = len(base)
    mats = rot.as_matrix().reshape(b, 3, 3)
    coords = np.einsum("bij,nj->bni", mats, base) + trans[:, None, :]

    energy = np.zeros(b)
    grad = np.zeros((b, n, 3)) if want_derivs else None
    for key, idxs in key_groups.items():
        pts = coords[:, idxs, :].reshape(-1, 3)
        if want_derivs:
            val, g = maps.value_and_force(key, pts)
            grad[:, idxs, :] = g.reshape(b, len(idxs), 3)
        else:
            val = maps.interpolate(key, pts)
        energy += val.reshape(b, len(idxs)).sum(axis=1)

    if not want_derivs:
        return energy, None, None

    force_sum = grad.sum(axis=1)
    arms = coords - trans[:, None, :]
    torque = np.cross(arms, grad).sum(axis=1)
    return energy, force_sum, torque


def _minimise_batch(
    base: np.ndarray,
    rot: Rotation,
    trans: np.ndarray,
    key_groups: dict[tuple, list[int]],
    maps: GridMaps,
    n_iter: int = 160,
    step_t0: float = 0.45,
    step_r0: float = 0.18,
):
    """Adaptive rigid-body descent, run on all poses simultaneously.

    Each pose carries its own step length, grown on success and halved on
    failure. Orientation updates are applied as incremental rotations, for
    which the torque is the exact gradient, avoiding any need to
    differentiate a global rotation parameterisation.
    """
    b = len(trans)
    step_t = np.full(b, step_t0)
    step_r = np.full(b, step_r0)
    energy, force, torque = _energy_and_derivs(base, rot, trans, key_groups, maps)

    best_e = energy.copy()
    best_trans = trans.copy()
    best_quat = rot.as_quat().copy()

    for _ in range(n_iter):
        fn = np.linalg.norm(force, axis=1, keepdims=True) + 1e-9
        tn = np.linalg.norm(torque, axis=1, keepdims=True) + 1e-9
        new_trans = trans - (force / fn) * step_t[:, None]
        dw = -(torque / tn) * step_r[:, None]
        new_rot = Rotation.from_rotvec(dw) * rot

        new_e, new_force, new_torque = _energy_and_derivs(
            base, new_rot, new_trans, key_groups, maps
        )
        improved = new_e < energy

        trans = np.where(improved[:, None], new_trans, trans)
        quat = np.where(improved[:, None], new_rot.as_quat(), rot.as_quat())
        rot = Rotation.from_quat(quat)
        energy = np.where(improved, new_e, energy)
        force = np.where(improved[:, None], new_force, force)
        torque = np.where(improved[:, None], new_torque, torque)

        step_t = np.where(improved, np.minimum(step_t * 1.15, 1.2), step_t * 0.5)
        step_r = np.where(improved, np.minimum(step_r * 1.15, 0.5), step_r * 0.5)
        step_t = np.maximum(step_t, 1e-3)
        step_r = np.maximum(step_r, 4e-4)

        better = energy < best_e
        best_e = np.where(better, energy, best_e)
        best_trans = np.where(better[:, None], trans, best_trans)
        best_quat = np.where(better[:, None], rot.as_quat(), best_quat)

    return best_e, Rotation.from_quat(best_quat), best_trans


def dock(
    mol: Chem.Mol,
    receptor: TypedAtoms,
    box: Box,
    conf_strain: dict[int, float] | None = None,
    spacing: float = 0.30,
    n_starts: int = 20,
    n_mc: int = 10,
    max_confs: int | None = None,
    seed: int = 20261103,
    verbose: bool = False,
) -> tuple[list[Pose], GridMaps]:
    """Dock every conformer of ``mol``, returning poses sorted by score.

    All (conformer x random start) placements are optimised as one batch, then
    refined by rounds of Metropolis-accepted perturbation plus re-minimisation.
    """
    rng = np.random.default_rng(seed)
    conf_ids = [c.GetId() for c in mol.GetConformers()]
    if max_confs:
        conf_ids = conf_ids[:max_confs]

    lig0 = scoring.type_ligand(mol, conf_id=conf_ids[0])
    key_groups = _group_keys(scoring.ligand_class_keys(lig0))
    n_rot = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol)
    norm = 1.0 / (1.0 + scoring.W_ROT * n_rot)

    maps = scoring.build_grid_maps(
        receptor, box.centre, box.size, set(key_groups), spacing=spacing
    )
    maps.ensure_grads()

    half = np.asarray(box.size) / 2.0 - 2.5
    poses: list[Pose] = []

    for n, cid in enumerate(conf_ids):
        lig = scoring.type_ligand(mol, conf_id=cid)
        base = lig.coords - lig.coords.mean(axis=0)

        trans = box.centre + rng.uniform(-half, half, size=(n_starts, 3))
        rot = Rotation.random(n_starts, random_state=int(rng.integers(1 << 31)))
        energy, rot, trans = _minimise_batch(base, rot, trans, key_groups, maps)

        best_e, best_rot, best_trans = energy.copy(), rot, trans.copy()
        for _ in range(n_mc):
            p_trans = trans + rng.normal(0.0, 0.8, size=trans.shape)
            p_rot = Rotation.from_rotvec(
                rng.normal(0.0, 0.3, size=(n_starts, 3))
            ) * rot
            e2, r2, t2 = _minimise_batch(
                base, p_rot, p_trans, key_groups, maps, n_iter=90
            )
            accept = (e2 < energy) | (
                rng.random(n_starts) < np.exp(-(e2 - energy) / 0.6)
            )
            quat = np.where(accept[:, None], r2.as_quat(), rot.as_quat())
            rot = Rotation.from_quat(quat)
            trans = np.where(accept[:, None], t2, trans)
            energy = np.where(accept, e2, energy)

            better = e2 < best_e
            best_e = np.where(better, e2, best_e)
            best_quat = np.where(better[:, None], r2.as_quat(), best_rot.as_quat())
            best_rot = Rotation.from_quat(best_quat)
            best_trans = np.where(better[:, None], t2, best_trans)

        strain = (conf_strain or {}).get(cid, 0.0)
        order = np.argsort(best_e)
        for k in order[: max(1, n_starts // 4)]:
            coords = best_rot[int(k)].apply(base) + best_trans[int(k)]
            poses.append(Pose(
                coords=coords,
                score=float(best_e[int(k)]) * norm,
                conf_id=cid,
                strain=strain,
            ))
        if verbose and (n + 1) % 10 == 0:
            print(f"    docked {n + 1}/{len(conf_ids)} conformers, "
                  f"best so far {min(p.score for p in poses):.2f}")

    poses.sort(key=lambda p: p.total)
    return poses, maps


# --------------------------------------------------------------------------
# Rescoring, clustering, output
# --------------------------------------------------------------------------

def rescore(pose: Pose, mol: Chem.Mol, receptor: TypedAtoms) -> dict:
    """Exact (non-grid) rescore with a per-term breakdown."""
    lig = scoring.type_ligand(mol, conf_id=pose.conf_id)
    lig = TypedAtoms(pose.coords, lig.radii, lig.hydrophobic, lig.donor, lig.acceptor)
    n_rot = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol)
    _, bd = scoring.score_pair_lists(lig, receptor, n_rot=n_rot, breakdown=True)
    return bd


def finalize(
    poses: list[Pose],
    mol: Chem.Mol,
    receptor: TypedAtoms,
    rms_cut: float = 1.5,
    max_out: int = 10,
    rescore_n: int = 60,
) -> list[Pose]:
    """Cluster, then re-rank on the exact score rather than the grid score.

    Grid interpolation carries a few tenths of a kcal/mol of error, which is
    fine for driving the search but not for ranking final candidates, so the
    surviving poses are recomputed without interpolation.
    """
    for p in poses[:rescore_n]:
        lig = scoring.type_ligand(mol, conf_id=p.conf_id)
        moved = TypedAtoms(p.coords, lig.radii, lig.hydrophobic,
                           lig.donor, lig.acceptor)
        n_rot = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol)
        p.exact = float(scoring.score_pair_lists(moved, receptor, n_rot=n_rot))
    ranked = sorted(poses[:rescore_n], key=lambda p: p.total)
    return cluster(ranked, rms_cut=rms_cut, max_out=max_out)


def cluster(poses: list[Pose], rms_cut: float = 1.5, max_out: int = 20) -> list[Pose]:
    """Greedy RMSD clustering (atom order is shared across conformers)."""
    kept: list[Pose] = []
    for p in poses:
        if any(
            np.sqrt(((p.coords - k.coords) ** 2).sum(axis=1).mean()) < rms_cut
            for k in kept
        ):
            continue
        kept.append(p)
        if len(kept) >= max_out:
            break
    return kept


def pose_to_mol(pose: Pose, mol: Chem.Mol) -> Chem.Mol:
    """Rebuild a full molecule (with H) positioned at a docked pose."""
    m = Chem.Mol(mol)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    conf = Chem.Conformer(m.GetConformer(pose.conf_id))
    src = np.array(m.GetConformer(pose.conf_id).GetPositions())

    # Rigid transform that maps the stored conformer onto the docked pose.
    a = src[heavy] - src[heavy].mean(axis=0)
    b = pose.coords - pose.coords.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    moved = (src - src[heavy].mean(axis=0)) @ rot + pose.coords.mean(axis=0)

    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, moved[i].tolist())
    m.RemoveAllConformers()
    m.AddConformer(conf, assignId=True)
    return m


def write_poses(poses: list[Pose], mol: Chem.Mol, path: Path,
                extra: list[dict] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(path))
    for i, p in enumerate(poses):
        m = pose_to_mol(p, mol)
        m.SetProp("_Name", f"pose_{i + 1}")
        m.SetProp("grid_score", f"{p.score:.3f}")
        m.SetProp("conformer_strain", f"{p.strain:.3f}")
        m.SetProp("total_score", f"{p.total:.3f}")
        if extra and i < len(extra):
            for k, v in extra[i].items():
                m.SetProp(str(k), str(v))
        w.write(m)
    w.close()


# --------------------------------------------------------------------------
# Symmetry-aware RMSD (for re-docking validation)
# --------------------------------------------------------------------------

def symmetry_rmsd(ref_mol: Chem.Mol, ref_coords: np.ndarray,
                  probe_coords: np.ndarray,
                  mask: np.ndarray | None = None) -> float:
    """Minimum heavy-atom RMSD over all graph automorphisms of ``ref_mol``.

    Both coordinate sets must be in ``ref_mol``'s heavy-atom order. ``mask``
    selects atoms actually present in the crystal model (others are ignored).
    """
    heavy = Chem.RemoveHs(Chem.Mol(ref_mol))
    matches = heavy.GetSubstructMatches(heavy, uniquify=False, useChirality=False,
                                        maxMatches=10000)
    if not matches:
        matches = [tuple(range(heavy.GetNumAtoms()))]
    if mask is None:
        mask = np.ones(len(ref_coords), dtype=bool)
    best = np.inf
    for m in matches:
        perm = np.asarray(m, dtype=int)
        diff = probe_coords[perm][mask] - ref_coords[mask]
        rms = np.sqrt((diff ** 2).sum(axis=1).mean())
        best = min(best, float(rms))
    return best
