# 6PPD-Quinone Protein Binder Design

A computational research project developing a reproducible workflow to design and evaluate protein binders against 6PPD-quinone, a contaminant derived from a tire additive.

The workflow combines protein backbone generation, ligand-aware sequence design, structural validation, and quantitative analysis. The current focus is reproducing established examples and verifying the interfaces between tools before beginning target-specific design.



## Architecture

```mermaid
flowchart TD
  A[Host audit and source checks] --> B[Original RFdiffusion example]
  B --> C[RFdiffusion3 IAI example]
  C --> D[LigandMPNN and independent prediction]
  D --> E{Scientific reproduction gate}
  E -->|Pass| F[6PPD-Q chemistry and pilot]
  F --> G[De novo and scaffold strategies]
  G --> H[Sequence design and refolding]
  H --> I[Geometry and specificity controls]
  I --> J{Independent simulation review}
  J -->|Pass| K[MD pilot and replicas]
  H --> L[Candidate evidence table]
  I --> L
  K --> L
  L --> M[Dashboard and report]
```


## Current Status

Original RFdiffusion has successfully generated a 150-residue backbone on a local NVIDIA GTX 1080. LigandMPNN has also generated and validated two sequences from an official reference structure in a separate CPU experiment.

The first RFdiffusion3 ligand-conditioned run stopped during initialization because of an AtomWorks dependency mismatch. A corrective version pin has been identified, but successful inference after that correction remains unverified.

No 6PPD-quinone binder candidates have been generated yet.

| Component | Progress |
|---|---|
| Local hardware and software diagnostics | Completed |
| Original RFdiffusion inference | Completed on GTX 1080 |
| LigandMPNN reference inference | Completed on CPU |
| Sequence and structural identity checks | Implemented and tested |
| RFdiffusion3 IAI reproduction | Inputs prepared; initialization failure diagnosed |
| 6PPD-quinone chemical identity | Reference metadata and stereoisomer identities checked |
| Ligand preparation | Implemented and tested with a small-molecule fixture |
| Workflow orchestration and provenance | Implemented and tested for initial stages |
| Interactive dashboard | Implemented and application-tested |
| Docking and specificity evaluation | Planned |
| Molecular dynamics | Analysis utilities tested on synthetic trajectories; simulations pending |

## Results So Far

### Original RFdiffusion

The documented unconditional generation workflow produced one 150-residue backbone using the base checkpoint.

- Hardware: NVIDIA GTX 1080 with 8 GB VRAM.
- Environment: Python 3.9.25, PyTorch 1.9.1 with CUDA 11.1, and DGL 0.9.1post1.
- Model-reported design time: 1.28 minutes.
- Total elapsed time: 133.657 seconds.
- Output: one chain with residues numbered consecutively from 1 to 150.
- All 600 backbone atom positions were finite, with complete N, Cα, C, and O atoms.
- Adjacent Cα distances ranged from 3.68 to 3.81 Å.

Three peptide C–N distances were shorter than 1.20 Å and require further geometry review. The glycine-labeled output provides a backbone for subsequent sequence design. Its foldability has not been independently evaluated.

### LigandMPNN

A separate CPU experiment used the official 1BC8 reference structure, which contains protein, DNA, and zinc.

- Generated two sequences of 93 residues each.
- Used seed 111, sampling temperature 0.1, and ligand atom context.
- Verified FASTA sequences against output PDB residue identities.
- Preserved 372 protein backbone atoms and 406 nonwater context heavy atoms.
- Repeated the run with the same seed and obtained identical FASTA and backbone files on the same host.
- Observed approximately 3.2 seconds per two-sequence run.
- The two generated sequences shared 76 of 93 positions.

Side-chain packing was disabled. These outputs retain the reference backbone coordinates and have not undergone independent structure prediction.

### RFdiffusion3

The official IAI small-molecule example was selected for ligand-conditioned reproduction.

The initial configuration requests one 180-residue design with fixed IAI ligand atoms, seed 42, and legacy inference mode.

The first CPU attempt failed while constructing the preprocessing pipeline. The pinned Foundry source passed arguments that were incompatible with newer AtomWorks releases. Inspection identified AtomWorks 3.0.1 as supporting the required constructor arguments.

The corrected installation and complete inference run still require validation.

## Implemented Software

The project includes:

- Read-only environment diagnostics.
- Configuration-driven execution with explicit inputs and outputs.
- Command logs, random seeds, runtime records, and file checksums.
- Resume checks and preservation of failed attempts.
- Scientific evidence gates before target-specific design.
- RDKit ligand preparation with stereochemistry and atom mapping.
- Structural parsing, aligned RMSD, contact distances, and clash screening.
- Sequence composition and Pareto comparison utilities.
- LigandMPNN sequence, coordinate, and probability-output validation.
- Trajectory-coordinate analysis for RMSD, RMSF, ligand displacement, and contact occupancy.
- HTML reporting and a Streamlit dashboard for inspecting results.

Synthetic fixtures are labeled explicitly. The dashboard provides a separate view for actual reference-inference outputs.

## Repository Organization

| Directory | Contents |
|---|---|
| `configs/` | Experiment settings and official reference configurations |
| `environment/` | Diagnostic scripts and dependency definitions |
| `data/` | Reference structures, chemical metadata, and manifests |
| `scripts/` | Execution, preparation, validation, and analysis code |
| `workflows/` | Initial Snakemake integration |
| `tests/` | Automated checks and small test fixtures |
| `dashboard/` | Interactive result inspection |
| `results/` | Generated outputs and candidate tables |
| `reports/` or `notes/` | Progress records, methods, and known limitations |
| `evidence/` | Selected results included in the public snapshot |

## Run the Initial Software Workflow

From the repository root with Python 3.12:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-analysis.txt

python -m pytest -q

python scripts/pipeline.py dry-run \
  --config configs/smoke.yaml

python scripts/pipeline.py run \
  --config configs/smoke.yaml \
  --run-dir results/my_smoke
~~~

The smoke workflow exercises analysis and reporting with synthetic inputs. Model inference requires its own environment, source checkout, and checkpoints.

## Next Milestones

1. Verify the AtomWorks correction and complete one RFdiffusion3 IAI run.
2. Check ligand identity, constrained geometry, backbone continuity, pocket contacts, and clashes.
3. Generate sequences for the reproduced ligand-containing backbone using LigandMPNN.
4. Independently predict the resulting complexes and assess fold and pocket preservation.
5. Review reproduction results before preparing the 6PPD-quinone design pilot.
6. Develop matched docking controls and validated ligand parameters before production MD.

## Scientific Interpretation

Current results establish functionality for individual workflow components. End-to-end ligand-conditioned design and independent refolding remain incomplete.

Sequence-model confidence, structural prediction confidence, docking scores, and trajectory stability measure different properties. Experimental binding affinity and specificity remain future validation requirements.

## Upstream Software

- [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion)
- [RFdiffusion3 / Foundry](https://github.com/RosettaCommons/foundry)
- [LigandMPNN](https://github.com/dauparas/LigandMPNN)

Retain upstream licenses when redistributing their code or reference materials.
