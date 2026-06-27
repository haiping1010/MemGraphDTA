# Model Files

MemGraphDTA requires the following model-related files:

weights/model_out900.model
weights/amino_acid_vectors_20dim.pkl

## File Description

model_out900.model: trained MemGraphDTA model weights.

amino_acid_vectors_20dim.pkl: static 20-dimensional amino acid embedding dictionary derived from ESM2 representations.

## Protein Input Length

The released model expects a fixed protein input length of 1020 amino acids.

For proteins longer than 1020 amino acids, users should split the sequence into 1020-aa segments before prediction. For proteins shorter than 1020 amino acids, the preprocessing step pads the sequence to the required fixed length.

## Large File Notice

The model weight file may be too large for standard GitHub upload. If necessary, use Git LFS, GitHub Releases, Zenodo, or another external archive to distribute the weight file.
