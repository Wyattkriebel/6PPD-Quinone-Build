"""Input preparation and output triage for the GPU de-novo design track.

The template track in this repository (stages 3-4) reprograms an existing
scaffold, which is why it can run end to end on a laptop. The complementary
approach is to generate a binding pocket from scratch:

    RFdiffusion-AA  ->  LigandMPNN  ->  structure prediction  ->  filter

Those models need a GPU and multi-gigabyte weights, so this module does not
run them. It does the two parts that *are* reproducible here: write the input
files they consume, and read, re-dock and rank whatever they produce, using
the same validated scoring function as the rest of the workflow.

Tooling, for reference:
  RFdiffusion-AA  Krishna et al., Science 384:eadl2528 (2024)
                  github.com/baker-laboratory/rf_diffusion_all_atom
  LigandMPNN      Dauparas et al., Nat. Methods 22:717 (2025)
                  github.com/dauparas/LigandMPNN
  Boltz-2         github.com/jwohlwend/boltz   (or Chai-1, AlphaFold3)

Command templates emitted below follow each tool's documented interface, but
flag names drift between releases: check them against the version you have
installed rather than assuming these run as-is.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from . import dock, scoring
from .pdbtools import atom_array


@dataclasses.dataclass
class DenovoJob:
    """Everything the GPU stage needs, written to one directory."""

    workdir: Path
    ligand_sdf: Path
    n_designs: int
    contig: str
    ligand_code: str = "PDQ"

    def to_dict(self) -> dict:
        return {
            "workdir": str(self.workdir),
            "ligand_sdf": str(self.ligand_sdf),
            "n_designs": self.n_designs,
            "contig": self.contig,
            "ligand_code": self.ligand_code,
        }


def prepare(
    mol: Chem.Mol,
    workdir: Path,
    conf_id: int = 0,
    n_designs: int = 1000,
    length_range: tuple[int, int] = (70, 110),
) -> DenovoJob:
    """Write the ligand and a job description for the GPU stage.

    ``length_range`` brackets the scaffold size: a 292 A^3 ligand needs a
    pocket that a small alpha/beta domain can enclose, and shorter designs
    both fold more reliably and express better than long ones.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    sdf = workdir / "6PPDQ_ligand.sdf"
    writer = Chem.SDWriter(str(sdf))
    m = Chem.Mol(mol)
    keep = conf_id
    for conf in list(m.GetConformers()):
        if conf.GetId() != keep:
            m.RemoveConformer(conf.GetId())
    writer.write(m)
    writer.close()

    contig = f"{length_range[0]}-{length_range[1]}"
    job = DenovoJob(workdir=workdir, ligand_sdf=sdf,
                    n_designs=n_designs, contig=contig)
    (workdir / "job.json").write_text(json.dumps(job.to_dict(), indent=2))
    (workdir / "COMMANDS.md").write_text(command_templates(job))
    return job


def command_templates(job: DenovoJob) -> str:
    """Documented, copy-adjustable commands for the GPU stage."""
    return f"""# GPU stage commands (verify flags against your installed versions)

Ligand: `{job.ligand_sdf.name}` - 6PPD-quinone, one low-energy conformer.
Target scaffold length: {job.contig} residues.

## 1. Scaffold generation around the ligand (RFdiffusion-AA)

```bash
python run_inference.py \\
    inference.deterministic=True \\
    diffuser.T=200 \\
    inference.output_prefix={job.workdir}/rfaa/design \\
    inference.input_pdb=null \\
    inference.ligand={job.ligand_code} \\
    contigmap.contigs=[\\'{job.contig}\\'] \\
    inference.num_designs={job.n_designs}
```

RFdiffusion-AA reads the ligand from a PDB/SDF input; point it at
`{job.ligand_sdf.name}` (converted to the ligand block its config expects)
and keep the ligand fixed while the backbone is diffused around it.

## 2. Sequence design in the presence of the ligand (LigandMPNN)

```bash
python run.py \\
    --model_type ligand_mpnn \\
    --pdb_path_multi {job.workdir}/rfaa/design_list.json \\
    --out_folder {job.workdir}/ligandmpnn \\
    --batch_size 8 --number_of_batches 4 \\
    --temperature 0.1 \\
    --ligand_mpnn_use_side_chain_context 1
```

Use LigandMPNN rather than plain ProteinMPNN: it conditions on ligand atoms,
which is the whole point for a small-molecule pocket.

## 3. Structure prediction and self-consistency filter

Predict each designed sequence and keep those that fold back to the
diffused backbone (typical thresholds: backbone RMSD < 2 A, pLDDT > 80).

```bash
boltz predict {job.workdir}/ligandmpnn/seqs --out_dir {job.workdir}/boltz
```

## 4. Rank with this repository's validated scoring function

```bash
python scripts/05_rank_denovo.py --designs {job.workdir}/boltz
```

Stage 4 re-docks 6PPD-quinone into every predicted structure and counter-
screens against 6PPD, so de-novo and template-based candidates are ranked
on exactly the same basis.
"""


def rank_designs(
    design_pdbs: list[Path],
    mol: Chem.Mol,
    strain: dict[int, float],
    counter_mol: Chem.Mol | None = None,
    counter_strain: dict[int, float] | None = None,
    n_starts: int = 20,
    box_edge: float = 22.0,
) -> list[dict]:
    """Re-dock the target (and optionally 6PPD) into each predicted design."""
    rows: list[dict] = []
    for path in design_pdbs:
        try:
            atoms = atom_array(path)
        except Exception as exc:  # noqa: BLE001
            rows.append({"design": path.name, "error": str(exc)})
            continue
        receptor = scoring.type_protein(atoms)
        centre = atoms.coords.mean(axis=0)
        box = dock.Box.cubic(centre, edge=box_edge)
        poses, _ = dock.dock(mol, receptor, box, conf_strain=strain,
                             n_starts=n_starts)
        top = dock.finalize(poses, mol, receptor, max_out=3)
        row = {
            "design": path.name,
            "n_residues": int(len(set(atoms.res_seqs))),
            "6PPDQ_affinity": round(top[0].affinity, 2),
        }
        if counter_mol is not None:
            cposes, _ = dock.dock(counter_mol, receptor, box,
                                  conf_strain=counter_strain or {},
                                  n_starts=n_starts)
            ctop = dock.finalize(cposes, counter_mol, receptor, max_out=3)
            row["6PPD_affinity"] = round(ctop[0].affinity, 2)
            row["selectivity"] = round(top[0].affinity - ctop[0].affinity, 2)
        rows.append(row)
    rows.sort(key=lambda r: r.get("6PPDQ_affinity", 0.0))
    return rows
