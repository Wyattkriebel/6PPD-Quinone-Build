"""Fetching, parsing and summarising protein scaffolds from the RCSB PDB.

Downloaded coordinate files are treated as untrusted input: they are written
into a dedicated ``data/pdb`` directory and only ever parsed, never executed.
"""

from __future__ import annotations

import dataclasses
import gzip
import io
import re
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, Select
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.Polypeptide import is_aa

RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U",
}

# Solvent / cryoprotectant / buffer heteroatoms that are not real ligands.
CRYSTALLISATION_JUNK = {
    "HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "TRS", "ACT",
    "CL", "NA", "K", "MG", "CA", "ZN", "MN", "NI", "CD", "IOD", "BR",
    "FMT", "ACY", "DMS", "NH4", "CO3", "NO3", "EPE", "MES", "IMD", "BME",
    "PG4", "P6G", "1PE", "2PE", "PGE", "SCN", "AZI", "FLC", "CIT", "TLA",
}


@dataclasses.dataclass
class ScaffoldSummary:
    pdb_id: str
    title: str
    resolution: float | None
    chains: dict[str, int]
    ligands: list[str]
    path: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class _CleanSelect(Select):
    """Keep one chain's standard amino acids only."""

    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):  # noqa: D102
        return chain.id == self.chain_id

    def accept_residue(self, residue):  # noqa: D102
        hetflag, _, _ = residue.id
        return hetflag == " " and residue.get_resname() in THREE_TO_ONE

    def accept_atom(self, atom):  # noqa: D102
        # Drop altloc B/C.. and hydrogens (the scoring function is united-atom).
        if atom.element == "H":
            return False
        alt = atom.get_altloc()
        return alt in (" ", "A")


def fetch(pdb_id: str, dest_dir: Path, timeout: float = 30.0) -> Path:
    """Download a PDB entry if not already cached. Returns the local path."""
    pdb_id = pdb_id.lower()
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{pdb_id}.pdb"
    if path.exists() and path.stat().st_size > 0:
        return path
    url = RCSB_URL.format(pdb_id=pdb_id.upper())
    req = urllib.request.Request(url, headers={"User-Agent": "ppdq-workflow/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    path.write_bytes(raw)
    return path


def load(path: Path, structure_id: str | None = None):
    parser = PDBParser(QUIET=True)
    return parser.get_structure(structure_id or path.stem, str(path))


def summarise(path: Path) -> ScaffoldSummary:
    """Extract title, resolution, chain lengths and real (non-solvent) ligands."""
    text = path.read_text(errors="replace")
    title = " ".join(
        line[10:80].strip() for line in text.splitlines()
        if line.startswith("TITLE")
    ).strip()
    res = None
    m = re.search(r"REMARK\s+2\s+RESOLUTION\.\s+([0-9.]+)\s+ANGSTROM", text)
    if m:
        res = float(m.group(1))

    structure = load(path)
    model = next(structure.get_models())
    chains: dict[str, int] = {}
    ligands: set[str] = set()
    for chain in model:
        n = 0
        for residue in chain:
            hetflag, _, _ = residue.id
            name = residue.get_resname().strip()
            if hetflag == " " and name in THREE_TO_ONE:
                n += 1
            elif name not in CRYSTALLISATION_JUNK:
                ligands.add(name)
        if n:
            chains[chain.id] = n
    return ScaffoldSummary(
        pdb_id=path.stem.upper(),
        title=title or "(no title)",
        resolution=res,
        chains=chains,
        ligands=sorted(ligands),
        path=str(path),
    )


def largest_chain(summary: ScaffoldSummary) -> str:
    return max(summary.chains.items(), key=lambda kv: kv[1])[0]


def write_clean_chain(path: Path, chain_id: str, out_path: Path) -> Path:
    """Write a single chain, standard residues, heavy atoms, altloc A only."""
    structure = load(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    io_ = PDBIO()
    io_.set_structure(structure)
    io_.save(str(out_path), select=_CleanSelect(chain_id))
    return out_path


def sequence(path: Path, chain_id: str | None = None) -> tuple[str, list[int]]:
    """One-letter sequence and the corresponding author residue numbers."""
    structure = load(path)
    model = next(structure.get_models())
    chain = model[chain_id] if chain_id else next(iter(model))
    seq: list[str] = []
    nums: list[int] = []
    for residue in chain:
        hetflag, resseq, _ = residue.id
        name = residue.get_resname().strip()
        if hetflag == " " and name in THREE_TO_ONE:
            seq.append(THREE_TO_ONE[name])
            nums.append(int(resseq))
    return "".join(seq), nums


@dataclasses.dataclass
class AtomArray:
    """Flat arrays describing a protein's heavy atoms (docking-friendly)."""

    coords: np.ndarray          # (N, 3) float
    elements: np.ndarray        # (N,) '<U2'
    atom_names: np.ndarray      # (N,) '<U4'
    res_names: np.ndarray       # (N,) '<U3'
    res_seqs: np.ndarray        # (N,) int
    chain_ids: np.ndarray       # (N,) '<U1'

    def __len__(self) -> int:
        return len(self.coords)

    def residue_keys(self) -> list[tuple[str, int, str]]:
        return [
            (self.chain_ids[i], int(self.res_seqs[i]), self.res_names[i])
            for i in range(len(self))
        ]

    def subset(self, mask: np.ndarray) -> "AtomArray":
        return AtomArray(
            coords=self.coords[mask],
            elements=self.elements[mask],
            atom_names=self.atom_names[mask],
            res_names=self.res_names[mask],
            res_seqs=self.res_seqs[mask],
            chain_ids=self.chain_ids[mask],
        )


def atom_array(path: Path, chain_id: str | None = None) -> AtomArray:
    """Load heavy protein atoms into flat numpy arrays."""
    structure = load(path)
    model = next(structure.get_models())
    chains = [model[chain_id]] if chain_id else list(model)
    coords, elements, names, resnames, resseqs, chainids = [], [], [], [], [], []
    for chain in chains:
        for residue in chain:
            hetflag, resseq, _ = residue.id
            rname = residue.get_resname().strip()
            if hetflag != " " or rname not in THREE_TO_ONE:
                continue
            for atom in residue:
                if atom.element == "H":
                    continue
                if atom.get_altloc() not in (" ", "A"):
                    continue
                coords.append(atom.get_coord())
                elements.append(atom.element or atom.get_name()[0])
                names.append(atom.get_name().strip())
                resnames.append(rname)
                resseqs.append(int(resseq))
                chainids.append(chain.id)
    if not coords:
        raise ValueError(f"no protein atoms parsed from {path}")
    return AtomArray(
        coords=np.asarray(coords, dtype=float),
        elements=np.asarray(elements, dtype="<U2"),
        atom_names=np.asarray(names, dtype="<U4"),
        res_names=np.asarray(resnames, dtype="<U3"),
        res_seqs=np.asarray(resseqs, dtype=int),
        chain_ids=np.asarray(chainids, dtype="<U1"),
    )


def hetero_atom_array(
    path: Path,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
) -> AtomArray | None:
    """Heavy atoms of hetero-compounds (cofactors, metals, crystal ligands).

    Cofactors often form part of the binding site - duroquinone in 1QRD, for
    instance, stacks directly on FAD - so they must be present in the
    receptor model or the pocket geometry is wrong.
    """
    structure = load(path)
    model = next(structure.get_models())
    exclude = {e.upper() for e in (exclude or set())} | CRYSTALLISATION_JUNK
    coords, elements, names, resnames, resseqs, chainids = [], [], [], [], [], []
    for chain in model:
        for residue in chain:
            hetflag, resseq, _ = residue.id
            rname = residue.get_resname().strip().upper()
            if hetflag == " " and rname in THREE_TO_ONE:
                continue
            if rname in exclude:
                continue
            if include is not None and rname not in {i.upper() for i in include}:
                continue
            for atom in residue:
                if atom.element == "H":
                    continue
                if atom.get_altloc() not in (" ", "A"):
                    continue
                coords.append(atom.get_coord())
                elements.append(atom.element or atom.get_name()[0])
                names.append(atom.get_name().strip())
                resnames.append(rname[:3])
                resseqs.append(int(resseq))
                chainids.append(chain.id)
    if not coords:
        return None
    return AtomArray(
        coords=np.asarray(coords, dtype=float),
        elements=np.asarray(elements, dtype="<U2"),
        atom_names=np.asarray(names, dtype="<U4"),
        res_names=np.asarray(resnames, dtype="<U3"),
        res_seqs=np.asarray(resseqs, dtype=int),
        chain_ids=np.asarray(chainids, dtype="<U1"),
    )


def hetero_atoms(path: Path, resname: str) -> np.ndarray:
    """Coordinates of a named hetero-compound (e.g. a crystallographic ligand)."""
    structure = load(path)
    model = next(structure.get_models())
    out = []
    for chain in model:
        for residue in chain:
            if residue.get_resname().strip() == resname.upper():
                for atom in residue:
                    if atom.element != "H":
                        out.append(atom.get_coord())
    return np.asarray(out, dtype=float)
