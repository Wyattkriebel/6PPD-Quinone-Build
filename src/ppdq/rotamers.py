"""An empirical side-chain rotamer library harvested from real structures.

Rather than hard-coding ideal internal coordinates, side-chain conformations
are read out of high-resolution PDB entries in the local backbone frame of
each residue, then clustered. Grafting a rotamer onto a different position is
therefore just a change of frame, and every conformation used is one that has
actually been observed in a crystal structure.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .pdbtools import THREE_TO_ONE, load

# Residues available for pocket design. Glycine (no side chain), proline
# (backbone-restraining) and cysteine (unwanted disulfides) are excluded.
DESIGN_ALPHABET = (
    "ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "TYR",
    "SER", "THR", "ASN", "GLN", "HIS", "ASP", "GLU", "LYS", "ARG",
)

BACKBONE = {"N", "CA", "C", "O", "OXT"}


@dataclasses.dataclass
class RotamerLibrary:
    """Side-chain coordinates in a canonical local backbone frame."""

    atom_names: dict[str, list[str]]        # resname -> side-chain atom names
    rotamers: dict[str, np.ndarray]         # resname -> (n_rot, n_atoms, 3)
    populations: dict[str, np.ndarray]      # resname -> (n_rot,) cluster sizes

    def types(self) -> list[str]:
        return sorted(self.rotamers)

    def summary(self) -> dict:
        return {
            r: {
                "n_rotamers": int(self.rotamers[r].shape[0]),
                "n_atoms": int(self.rotamers[r].shape[1]),
                "observations": int(self.populations[r].sum()),
            }
            for r in self.types()
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        for r in self.rotamers:
            payload[f"rot_{r}"] = self.rotamers[r]
            payload[f"pop_{r}"] = self.populations[r]
            payload[f"nam_{r}"] = np.array(self.atom_names[r], dtype="<U4")
        np.savez_compressed(path, **payload)

    @staticmethod
    def load(path: Path) -> "RotamerLibrary":
        z = np.load(path, allow_pickle=False)
        rot, pop, nam = {}, {}, {}
        for key in z.files:
            kind, res = key.split("_", 1)
            if kind == "rot":
                rot[res] = z[key]
            elif kind == "pop":
                pop[res] = z[key]
            elif kind == "nam":
                nam[res] = [str(s) for s in z[key]]
        return RotamerLibrary(atom_names=nam, rotamers=rot, populations=pop)


def backbone_frame(n: np.ndarray, ca: np.ndarray, c: np.ndarray):
    """Orthonormal frame at CA: e1 towards N, e3 normal to the N-CA-C plane."""
    e1 = n - ca
    e1 /= np.linalg.norm(e1) + 1e-9
    v = c - ca
    e3 = np.cross(e1, v)
    e3 /= np.linalg.norm(e3) + 1e-9
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=0)  # rows are basis vectors


def to_local(coords: np.ndarray, n, ca, c) -> np.ndarray:
    return (coords - ca) @ backbone_frame(n, ca, c).T


def to_global(local: np.ndarray, n, ca, c) -> np.ndarray:
    return local @ backbone_frame(n, ca, c) + ca


def _greedy_cluster(samples: np.ndarray, cut: float, max_keep: int):
    """Greedy RMSD clustering; returns (representatives, populations)."""
    reps: list[np.ndarray] = []
    counts: list[int] = []
    assigned = np.zeros(len(samples), dtype=bool)
    for i, s in enumerate(samples):
        if assigned[i]:
            continue
        d = np.sqrt(((samples - s) ** 2).sum(axis=2).mean(axis=1))
        members = (~assigned) & (d < cut)
        reps.append(samples[members].mean(axis=0))
        counts.append(int(members.sum()))
        assigned |= members
    order = np.argsort(counts)[::-1][:max_keep]
    return np.array([reps[i] for i in order]), np.array([counts[i] for i in order])


def build_library(
    pdb_paths: list[Path],
    cut: float = 0.8,
    max_per_type: int = 40,
    min_occupancy: float = 0.5,
) -> RotamerLibrary:
    """Harvest and cluster side-chain conformations from a set of structures."""
    collected: dict[str, list[np.ndarray]] = {}
    names: dict[str, list[str]] = {}

    for path in pdb_paths:
        try:
            structure = load(path)
        except Exception:  # noqa: BLE001 - skip unparsable entries
            continue
        model = next(structure.get_models())
        for chain in model:
            for residue in chain:
                hetflag, _, _ = residue.id
                res = residue.get_resname().strip().upper()
                if hetflag != " " or res not in DESIGN_ALPHABET:
                    continue
                try:
                    bb = {a: residue[a].get_coord() for a in ("N", "CA", "C")}
                except KeyError:
                    continue
                side = {}
                for atom in residue:
                    nm = atom.get_name().strip()
                    if nm in BACKBONE or atom.element == "H":
                        continue
                    if atom.get_altloc() not in (" ", "A"):
                        continue
                    if atom.get_occupancy() is not None and \
                            atom.get_occupancy() < min_occupancy:
                        continue
                    side[nm] = atom.get_coord()
                if not side:
                    continue
                if res not in names:
                    names[res] = sorted(side)
                if sorted(side) != names[res]:
                    continue  # incomplete or non-standard atom set
                arr = np.stack([side[nm] for nm in names[res]])
                collected.setdefault(res, []).append(
                    to_local(arr, bb["N"], bb["CA"], bb["C"])
                )

    rotamers, populations, kept_names = {}, {}, {}
    for res, samples in collected.items():
        s = np.stack(samples)
        reps, counts = _greedy_cluster(s, cut=cut, max_keep=max_per_type)
        rotamers[res] = reps
        populations[res] = counts
        kept_names[res] = names[res]

    # Alanine has only CB; guarantee it is present even if sampling missed it.
    if "ALA" not in rotamers and "LEU" in rotamers:
        cb_idx = kept_names["LEU"].index("CB")
        rotamers["ALA"] = rotamers["LEU"][:1, cb_idx:cb_idx + 1, :]
        populations["ALA"] = np.array([1])
        kept_names["ALA"] = ["CB"]

    return RotamerLibrary(kept_names, rotamers, populations)


def ensure_library(
    pdb_paths: list[Path],
    cache: Path,
    rebuild: bool = False,
    **kwargs,
) -> RotamerLibrary:
    if cache.exists() and not rebuild:
        return RotamerLibrary.load(cache)
    lib = build_library(pdb_paths, **kwargs)
    lib.save(cache)
    return lib
