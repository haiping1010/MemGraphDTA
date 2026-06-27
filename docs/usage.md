# Usage

## Input File

The input file should be a CSV file containing at least the following columns:

compound_id
SMILES
protein_sequence

The released MemGraphDTA model expects the protein sequence input to be represented with a fixed length of 1020 amino acids.

Sequences shorter than 1020 amino acids are padded automatically during prediction. Sequences longer than 1020 amino acids should be split into 1020-aa segments before prediction.

## Prediction
By default, the script automatically uses GPU when CUDA is available and falls back to CPU otherwise.
Run prediction with:
python scripts/predict.py \
  --input input.csv \
  --output predictions.csv \
  --model weights/model_out900.model \
  --aa_dict weights/amino_acid_vectors_20dim.pkl \


## CPU Prediction

python scripts/predict.py \
  --input input.csv \
  --output predictions.csv \
  --model weights/model_out900.model \
  --aa_dict weights/amino_acid_vectors_20dim.pkl \
  --device cpu

## Output File

The output CSV contains the original input columns and two additional columns:

Predicted_Affinity
status

Predicted_Affinity is the model-predicted affinity score. Higher values indicate stronger predicted binding affinity. The score should be interpreted as a computational prediction rather than an experimental measurement.
