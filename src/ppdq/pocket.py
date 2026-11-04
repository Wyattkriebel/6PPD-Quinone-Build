"""Grid-based binding-pocket detection (LIGSITE-style buriedness).

A point is counted as buried when, along a scan direction, protein is found
on *both* sides within a limited range - a "protein-solvent-protein" event.
Free points with enough such events over the seven cubic scan axes form
pocket clusters, which are then ranked by volume.

Reference: Hendlich, Rippmann & Barnickel (1997), *J. Mol. Graph. Model.*
15:359 (LIGSITE); the "seven directions, threshold 5" convention is theirs.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .pdbtools import AtomArray
from .scoring import DEFAULT_RADIUS, XS_RADII

# Three axes plus the four cubic diagonals.
SCAN_DIRECTIONS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
)

# Hydrophobic side-chain carbons/sulfurs used for the lining-character metric.
HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "CYS"}
AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}


@dataclasses.dataclass
class Pocket:
    rank: int
    n_points: int
    volume_A3: float
    centroid: np.ndarray
    extents_A: tuple[float, float, float]
    max_buriedness: int
    lining: list[tuple[str, int, str]]
    points: np.ndarray

    def summary(self) -> dict:
        res = [f"{r}{n}" for _, n, r in self.lining]
        hydrophobic = sum(1 for _, _, r in self.lining if r in HYDROPHOBIC_RESIDUES)
        aromatic = sum(1 for _, _, r in self.lining if r in AROMATIC_RESIDUES)
        return {
            "rank": self.rank,
            "volume_A3": round(self.volume_A3, 1),
            "n_grid_points": self.n_points,
            "centroid": [round(float(x), 2) for x in self.centroid],
            "extents_A": [round(float(x), 1) for x in self.extents_A],
            "max_buriedness": int(self.max_buriedness),
            "n_lining_residues": len(self.lining),
            "hydrophobic_fraction": round(hydrophobic / max(1, len(self.lining)), 2),
            "aromatic_fraction": round(aromatic / max(1, len(self.lining)), 2),
            "lining_residues": res,
        }


def _shift(a: np.ndarray, off: tuple[int, int, int]) -> np.ndarray:
    """result[i] = a[i + off], zero-padded outside the array."""
    out = np.zeros_like(a)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    for ax, o in enumerate(off):
        n = a.shape[ax]
        if o >= 0:
            if o >= n:
                return out
            src[ax] = slice(o, n)
            dst[ax] = slice(0, n - o)
        else:
            if -o >= n:
                return out
            src[ax] = slice(0, n + o)
            dst[ax] = slice(-o, n)
    out[tuple(dst)] = a[tuple(src)]
    return out


def _reachable(occ: np.ndarray, direction, max_steps: int) -> np.ndarray:
    found = np.zeros_like(occ, dtype=bool)
    for k in range(1, max_steps + 1):
        found |= _shift(occ, tuple(k * c for c in direction))
    return found


def detect(
    atoms: AtomArray,
    spacing: float = 0.8,
    probe: float = 1.4,
    margin: float = 5.0,
    scan_range: float = 11.0,
    min_psp: int = 5,
    min_volume: float = 60.0,
    max_pockets: int = 6,
    lining_cutoff: float = 5.0,
) -> list[Pocket]:
    """Find and rank pockets on a protein surface."""
    lo = atoms.coords.min(axis=0) - margin
    hi = atoms.coords.max(axis=0) + margin
    shape = tuple(int(np.ceil((hi[i] - lo[i]) / spacing)) + 1 for i in range(3))

    # Mark grid points inside the solvent-excluded protein volume.
    radii = np.array([
        XS_RADII.get(e.upper(), DEFAULT_RADIUS) for e in atoms.elements
    ])
    axes = [lo[i] + spacing * np.arange(shape[i]) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    tree = cKDTree(atoms.coords)
    r_max = float(radii.max() + probe)
    occ = np.zeros(len(pts), dtype=bool)
    for j, idxs in enumerate(tree.query_ball_point(pts, r_max)):
        if not idxs:
            continue
        jj = np.asarray(idxs, dtype=int)
        d = np.linalg.norm(atoms.coords[jj] - pts[j], axis=1)
        occ[j] = bool(np.any(d < radii[jj] + probe))
    occ = occ.reshape(shape)

    # Buriedness: count protein-solvent-protein events.
    max_steps = int(round(scan_range / spacing))
    buriedness = np.zeros(shape, dtype=np.int8)
    for d in SCAN_DIRECTIONS:
        plus = _reachable(occ, d, max_steps)
        minus = _reachable(occ, tuple(-c for c in d), max_steps)
        buriedness += (plus & minus).astype(np.int8)

    pocket_mask = (~occ) & (buriedness >= min_psp)
    labels, n_lab = ndimage.label(pocket_mask, structure=np.ones((3, 3, 3)))
    if n_lab == 0:
        return []

    voxel = spacing ** 3
    out: list[Pocket] = []
    sizes = ndimage.sum(pocket_mask, labels, index=np.arange(1, n_lab + 1))
    order = np.argsort(sizes)[::-1]

    for rank, li in enumerate(order[:max_pockets], start=1):
        label_id = int(li) + 1
        n_pts = int(sizes[li])
        if n_pts * voxel < min_volume:
            continue
        idx = np.argwhere(labels == label_id)
        coords = lo + idx * spacing
        _, s, vt = np.linalg.svd(coords - coords.mean(axis=0), full_matrices=False)
        proj = (coords - coords.mean(axis=0)) @ vt.T
        extents = tuple(float(x) for x in (proj.max(axis=0) - proj.min(axis=0)))

        near = tree.query_ball_point(coords, lining_cutoff)
        touched: set[int] = set()
        for lst in near:
            touched.update(lst)
        lining_keys = sorted({
            (atoms.chain_ids[i], int(atoms.res_seqs[i]), atoms.res_names[i])
            for i in touched
        }, key=lambda t: (t[0], t[1]))

        out.append(Pocket(
            rank=rank,
            n_points=n_pts,
            volume_A3=n_pts * voxel,
            centroid=coords.mean(axis=0),
            extents_A=extents,
            max_buriedness=int(buriedness[labels == label_id].max()),
            lining=lining_keys,
            points=coords,
        ))
    return out


def ligand_fits(pocket: Pocket, ligand_volume: float,
                ligand_max_dim: float) -> dict:
    """Crude shape-compatibility check between a pocket and a ligand."""
    return {
        "volume_ratio": round(pocket.volume_A3 / max(ligand_volume, 1e-6), 2),
        "longest_pocket_axis_A": round(max(pocket.extents_A), 1),
        "ligand_max_dim_A": round(ligand_max_dim, 1),
        "length_ok": bool(max(pocket.extents_A) >= 0.8 * ligand_max_dim),
        "volume_ok": bool(pocket.volume_A3 >= 0.9 * ligand_volume),
    }
