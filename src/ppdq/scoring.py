"""An AutoDock Vina-style empirical scoring function, implemented in numpy.

The published functional form and weights of Trott & Olson (2010),
*J. Comput. Chem.* 31:455, are reproduced here so the workflow is fully
self-contained and auditable - no external docking binary is required.

Terms act on the *surface* distance d = r - (R_i + R_j) with an 8 A cutoff:

    gauss1      exp(-(d/0.5)^2)                      w = -0.035579
    gauss2      exp(-((d-3)/2)^2)                     w = -0.005156
    repulsion   d^2  (d < 0 only)                     w =  0.840245
    hydrophobic piecewise-linear 1->0 over d=0.5..1.5  w = -0.035069
                (hydrophobic atom pairs only)
    hbond       piecewise-linear 1->0 over d=-0.7..0   w = -0.587439
                (donor/acceptor pairs only)

The reported affinity applies Vina's torsional normalisation
    score = inter / (1 + 0.058459 * N_rot)
"""

from __future__ import annotations

import dataclasses

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from .pdbtools import AtomArray

# --------------------------------------------------------------------------
# Published Vina parameters
# --------------------------------------------------------------------------

W_GAUSS1 = -0.035579
W_GAUSS2 = -0.005156
W_REPULSION = 0.840245
W_HYDROPHOBIC = -0.035069
W_HBOND = -0.587439
W_ROT = 0.058459
CUTOFF = 8.0

# X-S van der Waals radii (A)
XS_RADII = {
    "C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1,
    "F": 1.5, "CL": 1.8, "BR": 2.0, "I": 2.2, "SE": 2.0,
    "FE": 1.2, "ZN": 1.2, "MG": 1.2, "MN": 1.2, "CA": 1.2,
    "NA": 1.2, "K": 1.2, "CU": 1.2, "NI": 1.2, "CD": 1.2,
}
DEFAULT_RADIUS = 1.8

HALOGENS = {"F", "CL", "BR", "I"}

# --------------------------------------------------------------------------
# Protein atom typing tables
# --------------------------------------------------------------------------

# Carbons covalently bonded to a heteroatom; these are *not* hydrophobic.
#
# "Heteroatom" means anything other than carbon and hydrogen, so **sulfur
# counts**. Methionine CG/CE and cysteine CB are bonded to S and are
# therefore polar carbons, not hydrophobic ones. Getting this wrong was
# worth up to 0.3 kcal/mol: cross-checking against the official Vina binary
# showed systematically over-favourable scores for the 1RBP pocket, whose
# ligand sits 3.8-4.0 A from Met73 and Met88, while pockets without a
# methionine or cysteine in contact agreed to ~0.00.
POLAR_CARBONS: dict[str, set[str]] = {
    "_BACKBONE": {"CA", "C"},
    "ARG": {"CD", "CZ"},
    "ASN": {"CG"},
    "ASP": {"CG"},
    "CYS": {"CB"},
    "GLN": {"CD"},
    "GLU": {"CD"},
    "HIS": {"CG", "CD2", "CE1"},
    "LYS": {"CE"},
    "MET": {"CG", "CE"},
    "PRO": {"CD"},
    "SER": {"CB"},
    "THR": {"CB"},
    "TRP": {"CD1", "CE2"},
    "TYR": {"CZ"},
}

# Nitrogens bearing hydrogen -> hydrogen-bond donors.
N_DONORS: dict[str, set[str]] = {
    "_BACKBONE": {"N"},            # except proline, handled below
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"NE2"},                # HIE tautomer; see N_ACCEPTORS note below
    "LYS": {"NZ"},
    "TRP": {"NE1"},
}

# Nitrogens with an available lone pair -> acceptors.
#
# Histidine: a neutral imidazole carries exactly ONE ring N-H, so a single
# nitrogen cannot be both donor and acceptor. Treating both ring nitrogens
# as donor *and* acceptor double-counts hydrogen bonds; cross-checking
# against the official Vina binary showed this inflating scores by up to
# 0.29 kcal/mol wherever a histidine lined the pocket (His104 of 1RBP sits
# 3.9 A from the ligand), while agreement was ~0.00 for pockets without one.
# The HIE tautomer (H on NE2) is assumed, which is both the more common
# neutral form in proteins and what Meeko's receptor preparation assigns.
N_ACCEPTORS: dict[str, set[str]] = {
    "HIS": {"ND1"},
}

# Hydroxyl oxygens are both donor and acceptor; all other O are acceptors.
O_DONOR_ACCEPTORS: dict[str, set[str]] = {
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
}


@dataclasses.dataclass
class TypedAtoms:
    """Atoms reduced to exactly what the scoring function needs."""

    coords: np.ndarray        # (N, 3)
    radii: np.ndarray         # (N,)
    hydrophobic: np.ndarray   # (N,) bool
    donor: np.ndarray         # (N,) bool
    acceptor: np.ndarray      # (N,) bool

    _tree: object = dataclasses.field(default=None, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.coords)

    def tree(self) -> cKDTree:
        """Lazily built, cached KD-tree.

        The design scan evaluates tens of thousands of side-chain options
        against the same environment, so rebuilding this per call dominated
        the runtime.
        """
        if self._tree is None:
            object.__setattr__(self, "_tree", cKDTree(self.coords))
        return self._tree

    def class_key(self, i: int) -> tuple:
        return (
            round(float(self.radii[i]), 2),
            bool(self.hydrophobic[i]),
            bool(self.donor[i]),
            bool(self.acceptor[i]),
        )


def type_protein(atoms: AtomArray) -> TypedAtoms:
    n = len(atoms)
    radii = np.empty(n)
    hydrophobic = np.zeros(n, dtype=bool)
    donor = np.zeros(n, dtype=bool)
    acceptor = np.zeros(n, dtype=bool)

    for i in range(n):
        el = atoms.elements[i].upper()
        name = atoms.atom_names[i].upper()
        res = atoms.res_names[i].upper()
        radii[i] = XS_RADII.get(el, DEFAULT_RADIUS)

        if el == "C":
            polar = name in POLAR_CARBONS["_BACKBONE"] or name in POLAR_CARBONS.get(res, ())
            hydrophobic[i] = not polar
        elif el in HALOGENS:
            hydrophobic[i] = True
        elif el == "N":
            is_bb_n = name in N_DONORS["_BACKBONE"]
            if is_bb_n:
                donor[i] = res != "PRO"       # proline backbone N has no H
            if name in N_DONORS.get(res, ()):
                donor[i] = True
            if name in N_ACCEPTORS.get(res, ()):
                acceptor[i] = True
        elif el == "O":
            acceptor[i] = True
            if name in O_DONOR_ACCEPTORS.get(res, ()):
                donor[i] = True

    return TypedAtoms(atoms.coords.copy(), radii, hydrophobic, donor, acceptor)


def type_by_element(atoms: AtomArray) -> TypedAtoms:
    """Coarse element-only typing, for cofactors lacking connectivity.

    Without bond information a carbon cannot be classed reliably, so carbons
    are taken as hydrophobic and N/O as polar - adequate for cofactors that
    merely shape the pocket.
    """
    n = len(atoms)
    radii = np.array([XS_RADII.get(e.upper(), DEFAULT_RADIUS) for e in atoms.elements])
    els = np.array([e.upper() for e in atoms.elements])
    hydrophobic = (els == "C") | np.isin(els, list(HALOGENS))
    donor = np.isin(els, ["N", "O"])
    acceptor = np.isin(els, ["N", "O"])
    return TypedAtoms(atoms.coords.copy(), radii, hydrophobic, donor, acceptor)


def concat(*parts: TypedAtoms) -> TypedAtoms:
    """Merge typed atom sets. The result gets a fresh (unbuilt) KD-tree."""
    parts = [p for p in parts if p is not None and len(p)]
    return TypedAtoms(
        coords=np.concatenate([p.coords for p in parts]),
        radii=np.concatenate([p.radii for p in parts]),
        hydrophobic=np.concatenate([p.hydrophobic for p in parts]),
        donor=np.concatenate([p.donor for p in parts]),
        acceptor=np.concatenate([p.acceptor for p in parts]),
    )


def type_ligand(mol: Chem.Mol, conf_id: int = 0) -> TypedAtoms:
    """Type an RDKit molecule using its real connectivity (heavy atoms only)."""
    conf = mol.GetConformer(conf_id)
    pos = np.array(conf.GetPositions())

    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    coords = pos[idx]
    n = len(idx)
    radii = np.empty(n)
    hydrophobic = np.zeros(n, dtype=bool)
    donor = np.zeros(n, dtype=bool)
    acceptor = np.zeros(n, dtype=bool)

    for k, ai in enumerate(idx):
        atom = mol.GetAtomWithIdx(ai)
        el = atom.GetSymbol().upper()
        radii[k] = XS_RADII.get(el, DEFAULT_RADIUS)
        nbrs = [nb.GetSymbol().upper() for nb in atom.GetNeighbors()]
        n_h = atom.GetTotalNumHs(includeNeighbors=True)

        if el == "C":
            # Heteroatom = anything but C and H, so sulfur counts (see the
            # POLAR_CARBONS note).
            hydrophobic[k] = not any(
                s not in ("C", "H") for s in nbrs
            )
        elif el in HALOGENS:
            hydrophobic[k] = True
        elif el == "N":
            donor[k] = n_h > 0
            # A nitrogen conjugated into a carbonyl/aromatic system is a poor
            # acceptor; only treat sp3/pyridine-like N as accepting.
            conjugated = any(
                b.GetIsConjugated() for b in atom.GetBonds()
            )
            acceptor[k] = (n_h == 0) and not conjugated
        elif el == "O":
            acceptor[k] = True
            donor[k] = n_h > 0
        elif el == "S":
            donor[k] = n_h > 0

    return TypedAtoms(coords, radii, hydrophobic, donor, acceptor)


# --------------------------------------------------------------------------
# Pairwise terms
# --------------------------------------------------------------------------

def _terms(d: np.ndarray) -> tuple[np.ndarray, ...]:
    gauss1 = np.exp(-((d / 0.5) ** 2))
    gauss2 = np.exp(-(((d - 3.0) / 2.0) ** 2))
    repulsion = np.where(d < 0.0, d * d, 0.0)
    hydrophobic = np.clip(1.5 - d, 0.0, 1.0)
    hbond = np.clip(-d / 0.7, 0.0, 1.0)
    return gauss1, gauss2, repulsion, hydrophobic, hbond


def score_pair_lists(
    lig: TypedAtoms,
    rec: TypedAtoms,
    n_rot: int = 0,
    breakdown: bool = False,
):
    """Direct O(N*M) intermolecular score. Used for validation and reporting."""
    pairs = rec.tree().query_ball_point(lig.coords, CUTOFF)

    totals = np.zeros(5)
    for li, rlist in enumerate(pairs):
        if not rlist:
            continue
        rj = np.asarray(rlist, dtype=int)
        r = np.linalg.norm(rec.coords[rj] - lig.coords[li], axis=1)
        d = r - (lig.radii[li] + rec.radii[rj])
        g1, g2, rep, hyd, hb = _terms(d)

        hyd_mask = lig.hydrophobic[li] & rec.hydrophobic[rj]
        hb_mask = (lig.donor[li] & rec.acceptor[rj]) | (
            lig.acceptor[li] & rec.donor[rj]
        )
        totals[0] += g1.sum()
        totals[1] += g2.sum()
        totals[2] += rep.sum()
        totals[3] += (hyd * hyd_mask).sum()
        totals[4] += (hb * hb_mask).sum()

    weights = np.array([W_GAUSS1, W_GAUSS2, W_REPULSION, W_HYDROPHOBIC, W_HBOND])
    inter = float((weights * totals).sum())
    affinity = inter / (1.0 + W_ROT * n_rot)
    if breakdown:
        names = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
        return affinity, {
            "inter": round(inter, 3),
            "affinity": round(affinity, 3),
            "n_rot": n_rot,
            "raw": {k: round(float(v), 3) for k, v in zip(names, totals)},
            "weighted": {
                k: round(float(w * v), 3)
                for k, w, v in zip(names, weights, totals)
            },
        }
    return affinity


# --------------------------------------------------------------------------
# Precomputed grid maps (AutoGrid-style) for fast pose search
# --------------------------------------------------------------------------

@dataclasses.dataclass
class GridMaps:
    origin: np.ndarray            # (3,) lower corner
    spacing: float
    shape: tuple[int, int, int]
    maps: dict[tuple, np.ndarray]  # ligand class key -> (nx, ny, nz)
    out_of_box_penalty: float = 25.0
    grads: dict[tuple, np.ndarray] | None = None

    # -- trilinear machinery ------------------------------------------------

    def _prep(self, points: np.ndarray):
        n = np.array(self.shape)
        f = (points - self.origin) / self.spacing
        outside = ((f < 0) | (f > n - 1)).any(axis=1)
        fc = np.clip(f, 0, n - 1 - 1e-6)
        i0 = np.floor(fc).astype(np.intp)
        return i0, fc - i0, outside

    @staticmethod
    def _lerp(grid: np.ndarray, i0: np.ndarray, t: np.ndarray) -> np.ndarray:
        x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
        tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
        c00 = grid[x0, y0, z0] * (1 - tx) + grid[x1, y0, z0] * tx
        c10 = grid[x0, y1, z0] * (1 - tx) + grid[x1, y1, z0] * tx
        c01 = grid[x0, y0, z1] * (1 - tx) + grid[x1, y0, z1] * tx
        c11 = grid[x0, y1, z1] * (1 - tx) + grid[x1, y1, z1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        return c0 * (1 - tz) + c1 * tz

    def ensure_grads(self) -> None:
        """Precompute spatial derivative maps, enabling analytic forces."""
        if self.grads is None:
            self.grads = {
                k: np.stack(np.gradient(m, self.spacing), axis=0)
                for k, m in self.maps.items()
            }

    def interpolate(self, key: tuple, points: np.ndarray) -> np.ndarray:
        i0, t, outside = self._prep(points)
        val = self._lerp(self.maps[key], i0, t)
        return np.where(outside, self.out_of_box_penalty, val)

    def value_and_force(self, key: tuple, points: np.ndarray):
        """Energy and its spatial gradient at each point (one atom class)."""
        self.ensure_grads()
        i0, t, outside = self._prep(points)
        val = self._lerp(self.maps[key], i0, t)
        g = self.grads[key]
        grad = np.stack([self._lerp(g[d], i0, t) for d in range(3)], axis=1)
        if outside.any():
            val = np.where(outside, self.out_of_box_penalty, val)
            # Push stray atoms back towards the box centre.
            centre = self.origin + 0.5 * self.spacing * (np.array(self.shape) - 1)
            pull = points - centre
            norm = np.linalg.norm(pull, axis=1, keepdims=True) + 1e-9
            grad = np.where(outside[:, None], pull / norm * 5.0, grad)
        return val, grad

    def score(self, lig: TypedAtoms, keys: list[tuple], n_rot: int = 0) -> float:
        total = 0.0
        unique: dict[tuple, list[int]] = {}
        for i, k in enumerate(keys):
            unique.setdefault(k, []).append(i)
        for k, idxs in unique.items():
            total += float(self.interpolate(k, lig.coords[idxs]).sum())
        return total / (1.0 + W_ROT * n_rot)


_TABLE_DR = 0.01  # radial lookup resolution (A)


def _receptor_classes(rec: TypedAtoms) -> tuple[list[tuple], np.ndarray]:
    keys = [
        (round(float(rec.radii[i]), 2), bool(rec.hydrophobic[i]),
         bool(rec.donor[i]), bool(rec.acceptor[i]))
        for i in range(len(rec))
    ]
    uniq = sorted(set(keys))
    lookup = {k: i for i, k in enumerate(uniq)}
    return uniq, np.array([lookup[k] for k in keys], dtype=int)


def _radial_table(lig_key: tuple, rec_key: tuple, r_max: float) -> np.ndarray:
    """Weighted Vina energy as a function of centre-to-centre distance."""
    r = np.arange(0.0, r_max + _TABLE_DR, _TABLE_DR)
    lr, lhyd, ldon, lacc = lig_key
    rr, rhyd, rdon, racc = rec_key
    d = r - (lr + rr)
    g1, g2, rep, hyd, hb = _terms(d)
    val = W_GAUSS1 * g1 + W_GAUSS2 * g2 + W_REPULSION * rep
    if lhyd and rhyd:
        val = val + W_HYDROPHOBIC * hyd
    if (ldon and racc) or (lacc and rdon):
        val = val + W_HBOND * hb
    # Vina applies its 8 A cutoff to the centre-to-centre distance r, not to
    # the surface distance d. Cutting on d instead would wrongly include the
    # 8-12 A shell and bias every score downwards.
    val[r >= CUTOFF] = 0.0
    return val


def build_grid_maps(
    rec: TypedAtoms,
    centre: np.ndarray,
    size: float | tuple[float, float, float],
    ligand_classes: set[tuple],
    spacing: float = 0.4,
) -> GridMaps:
    """Precompute per-ligand-atom-class interaction maps over a box.

    Each map holds the full weighted Vina interaction energy a ligand atom of
    that class would feel at that point, so pose scoring reduces to a handful
    of trilinear interpolations.

    Implementation: receptor atoms are grouped into a small number of types,
    the radial energy profile of every (ligand class, receptor type) pair is
    tabulated once, and each atom then scatter-adds a table lookup into its
    local sub-box. Cost is proportional to the number of grid-point/atom
    pairs within the cutoff rather than to a Python loop over grid points.
    """
    if isinstance(size, (int, float)):
        size = (float(size),) * 3
    centre = np.asarray(centre, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    origin = centre - half
    shape = tuple(int(np.ceil(s / spacing)) + 1 for s in size)
    nx, ny, nz = shape

    class_list = sorted(ligand_classes)
    rec_keys, rec_class_idx = _receptor_classes(rec)

    # The radial cutoff is on r, so no atom beyond CUTOFF can contribute.
    max_reach = CUTOFF
    tables = {
        (li, ri): _radial_table(lk, rk, max_reach + spacing * 2)
        for li, lk in enumerate(class_list)
        for ri, rk in enumerate(rec_keys)
    }
    table_len = len(next(iter(tables.values())))

    maps = [np.zeros(shape) for _ in class_list]

    # Only atoms able to reach the box matter.
    lo_box = origin - max_reach
    hi_box = origin + np.array(shape) * spacing + max_reach
    near = np.all((rec.coords >= lo_box) & (rec.coords <= hi_box), axis=1)
    atom_idx = np.flatnonzero(near)

    axis_ranges = [np.arange(n) for n in shape]
    for ai in atom_idx:
        pos = rec.coords[ai]
        lo = np.maximum(np.ceil((pos - max_reach - origin) / spacing), 0).astype(int)
        hi = np.minimum(
            np.floor((pos + max_reach - origin) / spacing),
            np.array(shape) - 1,
        ).astype(int)
        if np.any(hi < lo):
            continue

        xs = origin[0] + spacing * axis_ranges[0][lo[0]:hi[0] + 1] - pos[0]
        ys = origin[1] + spacing * axis_ranges[1][lo[1]:hi[1] + 1] - pos[1]
        zs = origin[2] + spacing * axis_ranges[2][lo[2]:hi[2] + 1] - pos[2]
        r2 = (
            (xs ** 2)[:, None, None]
            + (ys ** 2)[None, :, None]
            + (zs ** 2)[None, None, :]
        )
        ridx = np.minimum(
            (np.sqrt(r2) / _TABLE_DR).astype(np.int32), table_len - 1
        )

        ri = int(rec_class_idx[ai])
        sl = (slice(lo[0], hi[0] + 1), slice(lo[1], hi[1] + 1),
              slice(lo[2], hi[2] + 1))
        for li in range(len(class_list)):
            maps[li][sl] += tables[(li, ri)][ridx]

    return GridMaps(
        origin=origin,
        spacing=spacing,
        shape=shape,
        maps={k: m for k, m in zip(class_list, maps)},
    )


def ligand_class_keys(lig: TypedAtoms) -> list[tuple]:
    return [lig.class_key(i) for i in range(len(lig))]
