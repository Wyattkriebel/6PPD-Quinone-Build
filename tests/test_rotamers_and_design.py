"""Rotamer grafting geometry and the design bookkeeping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ppdq import design, rotamers
from ppdq import pdbtools as pt

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "rotamers.npz"
SCAFFOLD_DIR = ROOT / "data" / "scaffolds"

needs_cache = pytest.mark.skipif(
    not CACHE.exists(),
    reason="rotamer library not built; run scripts/00_build_rotamers.py",
)


def test_backbone_frame_is_orthonormal():
    rng = np.random.default_rng(0)
    n, ca, c = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    f = rotamers.backbone_frame(n, ca, c)
    assert np.allclose(f @ f.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(f), 1.0, atol=1e-9)


def test_local_global_round_trip_is_exact():
    rng = np.random.default_rng(1)
    n, ca, c = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    coords = rng.normal(size=(6, 3))
    back = rotamers.to_global(rotamers.to_local(coords, n, ca, c), n, ca, c)
    assert np.allclose(back, coords, atol=1e-9)


def test_frame_is_translation_and_rotation_invariant():
    """Grafting must not depend on where the backbone sits in space."""
    rng = np.random.default_rng(2)
    n, ca, c = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    coords = rng.normal(size=(5, 3))
    local = rotamers.to_local(coords, n, ca, c)

    # Rigidly move the backbone; the local coordinates must be unchanged.
    from scipy.spatial.transform import Rotation
    rot = Rotation.random(random_state=7).as_matrix()
    shift = np.array([3.0, -2.0, 11.0])
    local2 = rotamers.to_local(
        coords @ rot.T + shift, n @ rot.T + shift,
        ca @ rot.T + shift, c @ rot.T + shift,
    )
    assert np.allclose(local, local2, atol=1e-9)


@needs_cache
def test_library_covers_the_design_alphabet():
    lib = rotamers.RotamerLibrary.load(CACHE)
    for res in rotamers.DESIGN_ALPHABET:
        assert res in lib.rotamers, f"missing rotamers for {res}"
        assert lib.rotamers[res].shape[0] >= 1
        assert lib.rotamers[res].shape[1] == len(lib.atom_names[res])


@needs_cache
def test_grafted_side_chains_have_sane_bond_geometry():
    lib = rotamers.RotamerLibrary.load(CACHE)
    rng = np.random.default_rng(4)
    # An arbitrary but valid backbone: ideal N-CA and CA-C bond lengths.
    ca = np.zeros(3)
    n = np.array([1.458, 0.0, 0.0])
    c = np.array([-0.55, 1.42, 0.0])
    for res in ("TRP", "TYR", "ASN", "LEU", "ARG", "HIS", "SER"):
        names = lib.atom_names[res]
        for local in lib.rotamers[res][:5]:
            g = rotamers.to_global(local, n, ca, c)
            cb = g[names.index("CB")]
            assert 1.45 < np.linalg.norm(cb - ca) < 1.62, f"{res} CA-CB"
            v1, v2 = cb - ca, n - ca
            ang = np.degrees(np.arccos(
                v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))))
            assert 100 < ang < 122, f"{res} N-CA-CB angle {ang:.1f}"


def test_protected_residues_are_never_designed():
    assert design.PROTECTED_WT == {"GLY", "PRO", "CYS"}
    for res in design.PROTECTED_WT:
        assert res not in rotamers.DESIGN_ALPHABET


def test_mutate_sequence_applies_and_validates():
    class FakePos:
        def __init__(self, resseq, wt):
            self.resseq = resseq
            self.wt = wt

    class FakeMut:
        def __init__(self, resseq, wt, to):
            self.position = FakePos(resseq, wt)
            self.to = to

    seq = "ACDEFG"
    nums = [10, 11, 12, 13, 14, 15]
    out = design.mutate_sequence(seq, nums, [FakeMut(12, "ASP", "TRP")])
    assert out == "ACWEFG"

    # A wild-type mismatch means the numbering is wrong; it must raise
    # rather than silently corrupt the sequence.
    with pytest.raises(ValueError):
        design.mutate_sequence(seq, nums, [FakeMut(12, "TYR", "TRP")])


def test_hbond_window_is_a_physical_distance_range():
    assert 2.4 <= design.HBOND_MIN < design.HBOND_MAX <= 3.6


@needs_cache
def test_apply_mutations_relabels_the_whole_residue():
    """Regression test for a real bug.

    Swapping a side chain while leaving the backbone labelled with the
    wild-type residue name produces a chimeric residue (backbone ALA, side
    chain TRP). Parsers collapse that back to alanine with stray atoms, so
    the mutation silently disappears from the written structure.
    """
    import numpy as np
    from ppdq import design as dz

    scaffold = SCAFFOLD_DIR / "1RBP_A.pdb"
    if not scaffold.exists():
        pytest.skip("scaffold cache missing; run scripts/03_screen_scaffolds.py")

    atoms = pt.atom_array(scaffold)
    lib = rotamers.RotamerLibrary.load(CACHE)

    idx = np.flatnonzero(atoms.res_seqs == 43)
    names = {str(atoms.atom_names[i]): i for i in idx}
    pos = dz.Position(
        chain="A", resseq=43, wt=str(atoms.res_names[idx[0]]),
        n=atoms.coords[names["N"]], ca=atoms.coords[names["CA"]],
        c=atoms.coords[names["C"]],
        side_idx=np.array([i for i in idx
                           if str(atoms.atom_names[i]) not in rotamers.BACKBONE]),
        bb_idx=np.array([i for i in idx
                         if str(atoms.atom_names[i]) in rotamers.BACKBONE]),
    )
    coords = rotamers.to_global(lib.rotamers["TRP"][0], pos.n, pos.ca, pos.c)
    mut = dz.Mutation(pos, "TRP",
                      dz.Option("TRP", 0, coords, -1.0, -1.0, 0), 0.0, 0)

    out, _ = dz.apply_mutations(atoms, [mut], lib)
    at43 = {str(out.res_names[i]) for i in np.flatnonzero(out.res_seqs == 43)}
    assert at43 == {"TRP"}, f"residue 43 is chimeric: {at43}"


@needs_cache
def test_written_mutant_survives_a_real_parser(tmp_path):
    """The mutation must still be there after a PDB write/read round trip."""
    import numpy as np
    from ppdq import design as dz

    scaffold = SCAFFOLD_DIR / "1RBP_A.pdb"
    if not scaffold.exists():
        pytest.skip("scaffold cache missing; run scripts/03_screen_scaffolds.py")

    atoms = pt.atom_array(scaffold)
    lib = rotamers.RotamerLibrary.load(CACHE)
    idx = np.flatnonzero(atoms.res_seqs == 43)
    names = {str(atoms.atom_names[i]): i for i in idx}
    pos = dz.Position(
        chain="A", resseq=43, wt=str(atoms.res_names[idx[0]]),
        n=atoms.coords[names["N"]], ca=atoms.coords[names["CA"]],
        c=atoms.coords[names["C"]],
        side_idx=np.array([i for i in idx
                           if str(atoms.atom_names[i]) not in rotamers.BACKBONE]),
        bb_idx=np.array([i for i in idx
                         if str(atoms.atom_names[i]) in rotamers.BACKBONE]),
    )
    coords = rotamers.to_global(lib.rotamers["TRP"][0], pos.n, pos.ca, pos.c)
    mut = dz.Mutation(pos, "TRP",
                      dz.Option("TRP", 0, coords, -1.0, -1.0, 0), 0.0, 0)
    out, _ = dz.apply_mutations(atoms, [mut], lib)

    path = tmp_path / "mutant.pdb"
    dz.write_pdb(out, path, title="test")
    seq, nums = pt.sequence(path, "A")
    assert seq[nums.index(43)] == "W"
