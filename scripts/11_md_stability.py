#!/usr/bin/env python3
"""Stage 11: molecular dynamics stability check on the designed proteins.

The design engine is rigid-backbone and solvent-free: side chains were placed
as library rotamers and never relaxed. This stage asks whether those placements
survive real dynamics, which is the cheapest way to find out that a design
rationale is geometrically wrong.

Specifically:

* do the designed side chains stay in the rotamers the model assigned, or do
  they immediately relax somewhere else?
* does the binding pocket stay open, or collapse once the ligand is absent
  and the backbone is free to move?
* is the designed protein as stable as its wild type?

**Scope, stated plainly.** This is *apo* protein dynamics with Amber14-SB and
GBn2 implicit solvent - a validated force field with no invented parameters.
It does **not** test the protein-ligand complex, because parameterising
6PPD-quinone needs GAFF (AmberTools) or SMIRNOFF (openff-toolkit), neither of
which is installable from PyPI. So this cannot confirm that the designed
hydrogen bond to the quinone carbonyl persists in solvent; it can only show
whether the side chain that would make it stays where the model put it.
Complex MD remains the main open computational gap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
from pdbfixer import PDBFixer

from ppdq import pocket
from ppdq.pdbtools import AtomArray

# chi1 is N-CA-CB-X, where X depends on the residue type.
CHI1_THIRD = {
    "SER": "OG", "THR": "OG1", "CYS": "SG", "VAL": "CG1", "ILE": "CG1",
}
BACKBONE = {"N", "CA", "C", "O", "OXT"}


class Collector:
    """Minimal in-memory trajectory reporter (avoids a trajectory library)."""

    def __init__(self, interval: int, atom_indices):
        self._interval = interval
        self._idx = np.asarray(atom_indices, dtype=int)
        self.frames: list[np.ndarray] = []

    def describeNextReport(self, simulation):  # noqa: N802 - OpenMM API
        steps = self._interval - simulation.currentStep % self._interval
        # (steps, positions, velocities, forces, energies, wrap)
        return (steps, True, False, False, False, None)

    def report(self, simulation, state):  # noqa: N802 - OpenMM API
        pos = state.getPositions(asNumpy=True).value_in_unit(u.angstrom)
        self.frames.append(pos[self._idx].copy())


def prepare(path: Path):
    """Add missing heavy atoms, terminal caps and hydrogens."""
    fixer = PDBFixer(filename=str(path))
    fixer.findMissingResidues()
    fixer.missingResidues = {}       # keep the model; do not build loops
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    return fixer.topology, fixer.positions


def residue_atom_map(topology):
    """Maps residue number -> {atom name: index}, and -> residue name."""
    atoms: dict[int, dict[str, int]] = {}
    names: dict[int, str] = {}
    for res in topology.residues():
        atoms.setdefault(int(res.id), {}).update(
            {a.name: a.index for a in res.atoms()}
        )
        names[int(res.id)] = res.name
    return atoms, names


def kabsch_fit(mobile: np.ndarray, ref: np.ndarray):
    """Rotation+translation that best superposes ``mobile`` onto ``ref``.

    Implicit-solvent simulations have no periodic box, so the molecule
    tumbles freely. RMSD computed without removing that rigid-body motion is
    dominated by overall rotation and is meaningless - it read 9 A for a
    protein that had barely changed shape.
    """
    mc, rc = mobile.mean(axis=0), ref.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (ref - rc))
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, mc, rc


def superpose(frame: np.ndarray, fit_rows, ref_fit: np.ndarray) -> np.ndarray:
    rot, mc, rc = kabsch_fit(frame[fit_rows], ref_fit)
    return (frame - mc) @ rot + rc


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 /= np.linalg.norm(b1) + 1e-12
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def as_atom_array(topology, coords, heavy_idx) -> AtomArray:
    """Build an AtomArray for a trajectory frame.

    ``heavy_idx`` is a list of atom *indices*, so the atom objects have to be
    looked up and then ordered to match the coordinate rows.
    """
    wanted = set(int(i) for i in heavy_idx)
    by_index = {a.index: a for a in topology.atoms() if a.index in wanted}
    atoms = [by_index[int(i)] for i in heavy_idx]
    return AtomArray(
        coords=coords,
        elements=np.array([a.element.symbol.upper() for a in atoms], dtype="<U2"),
        atom_names=np.array([a.name for a in atoms], dtype="<U4"),
        res_names=np.array([a.residue.name for a in atoms], dtype="<U3"),
        res_seqs=np.array([int(a.residue.id) for a in atoms], dtype=int),
        chain_ids=np.array(["A"] * len(atoms), dtype="<U1"),
    )


def run_one(path: Path, positions_of_interest: list[int], ns: float,
            replicas: int, platform_name: str, out_dir: Path,
            label: str, pocket_centre=None) -> dict:
    topology, positions = prepare(path)
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    system = ff.createSystem(
        topology, nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.6 * u.nanometer, constraints=app.HBonds,
    )
    platform = mm.Platform.getPlatformByName(platform_name)

    amap, resnames = residue_atom_map(topology)
    ca_idx = [amap[r]["CA"] for r in sorted(amap) if "CA" in amap[r]]
    heavy_idx = [a.index for a in topology.atoms()
                 if a.element is not None and a.element.symbol != "H"]
    track_idx = sorted(set(ca_idx) | set(heavy_idx))

    dt_ps = 2.0 / 1000.0
    steps = int(round(ns * 1000 / dt_ps))
    report_every = max(1, steps // 100)

    reps = []
    for rep in range(replicas):
        integrator = mm.LangevinMiddleIntegrator(
            310 * u.kelvin, 1 / u.picosecond, dt_ps * u.picoseconds)
        integrator.setRandomNumberSeed(1234 + rep)
        sim = app.Simulation(topology, system, integrator, platform)
        sim.context.setPositions(positions)
        sim.minimizeEnergy(maxIterations=2000)

        ref = sim.context.getState(getPositions=True).getPositions(
            asNumpy=True).value_in_unit(u.angstrom)
        sim.context.setVelocitiesToTemperature(310 * u.kelvin, 4321 + rep)
        sim.step(int(round(100 / dt_ps)))      # 100 ps equilibration

        collector = Collector(report_every, track_idx)
        sim.reporters.append(collector)
        sim.step(steps)

        frames = np.stack(collector.frames)
        pos_in_frame = {a: i for i, a in enumerate(track_idx)}

        ca_rows = [pos_in_frame[i] for i in ca_idx]
        ref_ca = ref[ca_idx]
        # Superpose on CA before measuring anything, so rigid-body tumbling
        # does not masquerade as structural change.
        aligned = np.stack([superpose(f, ca_rows, ref_ca) for f in frames])
        ca_rmsd = [
            float(np.sqrt(((f[ca_rows] - ref_ca) ** 2).sum(axis=1).mean()))
            for f in aligned
        ]

        side: dict[str, dict] = {}
        for resseq in positions_of_interest:
            names = amap.get(resseq)
            if not names:
                continue
            sc = [n for n in names
                  if n not in BACKBONE and not n.startswith("H")]
            if not sc:
                continue
            rows = [pos_in_frame[names[n]] for n in sc]
            ref_sc = ref[[names[n] for n in sc]]
            rmsd = [
                float(np.sqrt(((f[rows] - ref_sc) ** 2).sum(axis=1).mean()))
                for f in aligned
            ]
            resname = resnames.get(resseq, "")
            third = None
            for cand in (CHI1_THIRD.get(resname, "CG"), "CG"):
                if cand in names:
                    third = cand
                    break
            chis = []
            if third and all(n in names for n in ("N", "CA", "CB")):
                q = [pos_in_frame[names[n]] for n in ("N", "CA", "CB", third)]
                chis = [dihedral(f[q[0]], f[q[1]], f[q[2]], f[q[3]])
                        for f in frames]
            side[str(resseq)] = {
                "sidechain_rmsd_mean": round(float(np.mean(rmsd)), 2),
                "sidechain_rmsd_max": round(float(np.max(rmsd)), 2),
                "sidechain_rmsd_final": round(float(rmsd[-1]), 2),
                "chi1_mean": round(float(np.mean(chis)), 1) if chis else None,
                "chi1_sd": round(float(np.std(chis)), 1) if chis else None,
            }

        vols = []
        if pocket_centre is not None:
            centre = np.asarray(pocket_centre, dtype=float)
            heavy_rows = [pos_in_frame[i] for i in heavy_idx]
            for f in frames[:: max(1, len(frames) // 8)]:
                try:
                    arr = as_atom_array(topology, f[heavy_rows], heavy_idx)
                    pockets = pocket.detect(arr, max_pockets=8)
                except Exception as exc:  # noqa: BLE001
                    print(f"        pocket analysis skipped: "
                          f"{type(exc).__name__}: {exc}")
                    break
                if not pockets:
                    continue
                near = min(pockets,
                           key=lambda p: np.linalg.norm(p.centroid - centre))
                if np.linalg.norm(near.centroid - centre) < 9.0:
                    vols.append(near.volume_A3)

        reps.append({
            "replica": rep + 1,
            "ca_rmsd_mean": round(float(np.mean(ca_rmsd)), 2),
            "ca_rmsd_final": round(float(ca_rmsd[-1]), 2),
            "ca_rmsd_max": round(float(np.max(ca_rmsd)), 2),
            "sidechains": side,
            "pocket_volume_mean": (round(float(np.mean(vols)), 1)
                                   if vols else None),
            "pocket_volume_sd": (round(float(np.std(vols)), 1)
                                 if vols else None),
            "n_pocket_samples": len(vols),
        })
        print(f"    replica {rep + 1}: CA RMSD mean "
              f"{reps[-1]['ca_rmsd_mean']:.2f} A (final "
              f"{reps[-1]['ca_rmsd_final']:.2f}), pocket "
              f"{reps[-1]['pocket_volume_mean']} A^3")
        for rs, v in side.items():
            print(f"        residue {rs}: side-chain RMSD "
                  f"mean {v['sidechain_rmsd_mean']:.2f} / "
                  f"max {v['sidechain_rmsd_max']:.2f} A, "
                  f"chi1 {v['chi1_mean']} +/- {v['chi1_sd']} deg")

    return {"label": label, "structure": str(path), "ns_per_replica": ns,
            "replicas": reps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--ns", type=float, default=2.0)
    ap.add_argument("--replicas", type=int, default=2)
    ap.add_argument("--platform", default="OpenCL")
    ap.add_argument("--scaffolds", nargs="*", default=["4IAW", "1RBP"])
    args = ap.parse_args()

    screen = json.loads((args.root / "results" / "scaffold_screen" /
                         "scaffold_screen.json").read_text())
    centres = {s["pdb"]: s["pocket"]["centroid"]
               for s in screen["scaffolds"] if "pocket" in s}

    out_dir = args.root / "results" / "md"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"settings": {"ns_per_replica": args.ns,
                           "replicas": args.replicas,
                           "force_field": "amber14-all + implicit/gbn2",
                           "temperature_K": 310,
                           "platform": args.platform,
                           "scope": "apo protein only; ligand not parameterised"},
              "runs": []}

    for sc in args.scaffolds:
        rep_path = args.root / "results" / "design" / f"design_report_{sc.lower()}.json"
        if not rep_path.exists():
            continue
        design = json.loads(rep_path.read_text())
        muts = [m["resseq"] for m in design["mutations"]]
        if not muts:
            continue
        for which, path in (
            ("designed", args.root / "results" / "design" / f"{sc}_designed.pdb"),
            ("wild type", args.root / "data" / "scaffolds" / f"{sc}_A.pdb"),
        ):
            if not path.exists():
                continue
            print(f"\n=== {sc} {which}: {args.ns} ns x {args.replicas} "
                  f"replicas, tracking residues {muts} ===")
            try:
                res = run_one(path, muts, args.ns, args.replicas,
                              args.platform, out_dir, f"{sc} {which}",
                              pocket_centre=centres.get(sc))
            except Exception as exc:  # noqa: BLE001
                print(f"    FAILED {type(exc).__name__}: {exc}")
                report["runs"].append({"label": f"{sc} {which}",
                                       "error": str(exc)})
                continue
            res["mutated_positions"] = muts
            res["scaffold"] = sc
            res["which"] = which
            report["runs"].append(res)

    out = args.root / "results" / "md_stability.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
