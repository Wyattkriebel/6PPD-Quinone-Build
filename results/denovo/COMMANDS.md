# GPU stage commands (verify flags against your installed versions)

Ligand: `6PPDQ_ligand.sdf` - 6PPD-quinone, one low-energy conformer.
Target scaffold length: 70-110 residues.

## 1. Scaffold generation around the ligand (RFdiffusion-AA)

```bash
python run_inference.py \
    inference.deterministic=True \
    diffuser.T=200 \
    inference.output_prefix=/Users/alec/Documents/6PPD-Quinone-Build/results/denovo/rfaa/design \
    inference.input_pdb=null \
    inference.ligand=PDQ \
    contigmap.contigs=[\'70-110\'] \
    inference.num_designs=1000
```

RFdiffusion-AA reads the ligand from a PDB/SDF input; point it at
`6PPDQ_ligand.sdf` (converted to the ligand block its config expects)
and keep the ligand fixed while the backbone is diffused around it.

## 2. Sequence design in the presence of the ligand (LigandMPNN)

```bash
python run.py \
    --model_type ligand_mpnn \
    --pdb_path_multi /Users/alec/Documents/6PPD-Quinone-Build/results/denovo/rfaa/design_list.json \
    --out_folder /Users/alec/Documents/6PPD-Quinone-Build/results/denovo/ligandmpnn \
    --batch_size 8 --number_of_batches 4 \
    --temperature 0.1 \
    --ligand_mpnn_use_side_chain_context 1
```

Use LigandMPNN rather than plain ProteinMPNN: it conditions on ligand atoms,
which is the whole point for a small-molecule pocket.

## 3. Structure prediction and self-consistency filter

Predict each designed sequence and keep those that fold back to the
diffused backbone (typical thresholds: backbone RMSD < 2 A, pLDDT > 80).

```bash
boltz predict /Users/alec/Documents/6PPD-Quinone-Build/results/denovo/ligandmpnn/seqs --out_dir /Users/alec/Documents/6PPD-Quinone-Build/results/denovo/boltz
```

## 4. Rank with this repository's validated scoring function

```bash
python scripts/05_rank_denovo.py --designs /Users/alec/Documents/6PPD-Quinone-Build/results/denovo/boltz
```

Stage 4 re-docks 6PPD-quinone into every predicted structure and counter-
screens against 6PPD, so de-novo and template-based candidates are ranked
on exactly the same basis.
