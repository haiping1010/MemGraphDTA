# Input Format

MemGraphDTA predicts protein–ligand affinity from a small-molecule SMILES string and a protein amino acid sequence.

## Required CSV Columns

The input file should be a comma-separated CSV file containing at least the following columns:

```text
compound_id
SMILES
protein_sequence
mkdir -p docs weights models scripts

cat > requirements.txt <<'EOF'
numpy
pandas
networkx
rdkit
torch
torch-geometric
tqdm
scikit-learn
