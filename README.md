# MemGraphDTA

MemGraphDTA is a structure-independent deep learning framework for membrane protein-ligand affinity prediction. The model integrates molecular graph learning for ligand representation and ESM2-derived residue-level sequence representations for protein encoding, enabling affinity prediction without requiring explicit 3D binding pocket structures.

## Overview

MemGraphDTA predicts protein-ligand binding affinity from two inputs:

1. A small-molecule SMILES string.
2. A protein amino acid sequence represented as a fixed-length sequence input.

The ligand is encoded as a molecular graph, while the protein sequence is encoded using a static amino acid embedding dictionary derived from ESM2 representations and compressed to 20 dimensions. The current released model expects protein sequences to be represented with a fixed length of **1020 amino acids**.

For proteins longer than 1020 amino acids, users should split the protein sequence into 1020-aa segments before prediction. For proteins shorter than 1020 amino acids, the sequence can be padded to the required fixed length by the preprocessing script.

## Repository Structure

```text
MemGraphDTA/
     README.md
     requirements.txt
     LICENSE
     .gitignore
     models/
     __init__.py
     gcn.py
     weights/
        model_out900.model( please download from https://figshare.com/s/bb8d4895dab169c27baa )
        amino_acid_vectors_20dim.pkl
    scripts/
       predict.py
       prepare_input.py
    docs/
       input_format.md
```

## Installation

Create a Python environment and install the required dependencies:

```bash
conda create -n memgraphdta python=3.10 -y
conda activate memgraphdta
pip install -r requirements.txt
```

The model requires PyTorch, PyTorch Geometric, RDKit, NumPy and pandas. GPU acceleration is recommended but not required for small-scale prediction.

## Required Files

Before running prediction, make sure the following files are available:

```text
weights/model_out900.model
weights/amino_acid_vectors_20dim.pkl
models/gcn.py
scripts/predict.py
```

The model weight file may be large. If it is not included directly in the repository, download it from the release page or the external link provided by the authors, and place it under the `weights/` directory.

## Input Format

The prediction input should be a CSV file containing at least the following columns:

```text
compound_id
SMILES
protein_sequence
```

Column descriptions:

* `compound_id`: unique identifier for each molecule.
* `SMILES`: canonical or valid SMILES representation of the small molecule.
* `protein_sequence`: amino acid sequence used for prediction.

The protein sequence input should be **1020 amino acids in length** for the released model. If the original protein is longer than 1020 amino acids, users should split it into 1020-aa segments before prediction and run predictions for each segment separately.

## Prediction

Run affinity prediction with:

```bash
python scripts/predict.py \
  --input input.csv \
  --model weights/model_out900.model \
  --aa_dict weights/amino_acid_vectors_20dim.pkl \
  --output predictions.csv
```

The output file contains the predicted affinity score for each protein每ligand pair.

## Output Format

The output CSV contains the following columns:

```text
compound_id
SMILES
Predicted_Affinity
status
```

`Predicted_Affinity` is the model-predicted affinity score. Higher values indicate stronger predicted binding affinity. The score should be interpreted as a model-derived affinity ranking value rather than a direct experimental measurement.

## Notes on Long Protein Sequences

The released model uses a fixed protein input length of 1020 amino acids. For long proteins, users may divide the sequence into multiple 1020-aa segments with or without overlap, predict each segment separately, and then summarize the segment-level predictions using the maximum or mean predicted score.

For applications where the ligand is expected to bind to a local protein region, the maximum segment-level score may be useful for prioritization. However, segment-level predictions should be interpreted cautiously and may require further experimental or structural validation.


## License

This project is released under the license specified in the `LICENSE` file.

## Disclaimer

MemGraphDTA is intended for computational research use. Predicted affinity scores are not experimental binding measurements and should not be used as the sole basis for biological or clinical conclusions.
