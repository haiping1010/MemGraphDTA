```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generic prediction script for MemGraphDTA.

Input CSV must contain at least:
    compound_id, SMILES, protein_sequence

The released MemGraphDTA model expects a fixed protein input length of 1020 amino acids.
Sequences shorter than 1020 aa are padded automatically.
Sequences longer than 1020 aa are rejected by default. Users should split long proteins
into 1020-aa segments before prediction.

Example:
    python scripts/predict.py \
        --input input.csv \
        --output predictions.csv \
        --model weights/model_out900.model \
        --aa_dict weights/amino_acid_vectors_20dim.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import networkx as nx
from rdkit import Chem
from rdkit import RDLogger
from torch_geometric.data import Data, Batch

RDLogger.DisableLog("rdApp.warning")


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    from models.gcn import GCNNet
except ImportError as exc:
    raise ImportError(
        "Could not import GCNNet from models/gcn.py. "
        "Please make sure this script is placed under scripts/ and "
        "models/gcn.py exists in the repository root."
    ) from exc


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise ValueError(f"Input {x} is not in allowable set {allowable_set}.")
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def atom_features(atom):
    """Atom feature definition consistent with the released MemGraphDTA model."""
    return np.array(
        one_of_k_encoding_unk(
            atom.GetSymbol(),
            [
                "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg",
                "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
                "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
                "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr",
                "Cr", "Pt", "Hg", "Pb", "Unknown",
            ],
        )
        + one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + [atom.GetIsAromatic()],
        dtype=np.float32,
    )


def smiles_to_graph(smiles):
    """Convert a SMILES string into a PyTorch Geometric graph."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return None

    features = []
    for atom in mol.GetAtoms():
        feat = atom_features(atom)
        feat_sum = feat.sum()
        if feat_sum > 0:
            feat = feat / feat_sum
        features.append(feat)

    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])

    if len(edges) == 0:
        edge_index = [[0, 0]]
    else:
        graph = nx.Graph(edges).to_directed()
        edge_index = [[e1, e2] for e1, e2 in graph.edges]

    data = Data(
        x=torch.tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
    )
    return data

def clean_protein_sequence(seq):
    """Remove spaces/newlines and convert the sequence to uppercase."""
    return "".join(str(seq).split()).upper()


def sequence_to_tensor(seq, aa_dict, max_seq_len=1020, vector_dim=20, long_seq_mode="error"):
    """
    Convert a protein sequence into a fixed-length tensor.

    The released model expects max_seq_len = 1020 and vector_dim = 20.
    """
    seq = clean_protein_sequence(seq)

    if len(seq) > max_seq_len:
        if long_seq_mode == "error":
            raise ValueError(
                f"Protein sequence length is {len(seq)}, which is longer than "
                f"the model input length of {max_seq_len}. Please split the protein "
                f"sequence into {max_seq_len}-aa segments before prediction, or run "
                f"with --long_seq_mode truncate if truncation is intended."
            )
        elif long_seq_mode == "truncate":
            seq = seq[:max_seq_len]
        else:
            raise ValueError(f"Unsupported long_seq_mode: {long_seq_mode}")

    if "X" not in aa_dict:
        aa_dict["X"] = np.zeros(vector_dim, dtype=np.float32)

    encoded = np.zeros((max_seq_len, vector_dim), dtype=np.float32)

    for i, aa in enumerate(seq):
        aa_key = aa if aa in aa_dict else "X"
        encoded[i] = aa_dict[aa_key]

    return torch.tensor(encoded, dtype=torch.float32).reshape(max_seq_len, vector_dim)
def run_prediction(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)
    aa_dict_path = Path(args.aa_dict)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not aa_dict_path.exists():
        raise FileNotFoundError(f"Amino acid dictionary not found: {aa_dict_path}")

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    print("=" * 80)
    print("MemGraphDTA prediction")
    print("=" * 80)
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Model file: {model_path}")
    print(f"AA dictionary: {aa_dict_path}")
    print(f"Device: {device}")
    print(f"Protein input length: {args.max_seq_len} aa")
    print("=" * 80)

    df = pd.read_csv(input_path)

    required_cols = [args.compound_id_col, args.smiles_col, args.protein_col]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Existing columns: {list(df.columns)}"
        )

    with open(aa_dict_path, "rb") as f:
        aa_dict = pickle.load(f)

    model = GCNNet()
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    output_rows = []
    batch_graphs = []
    batch_meta = []

    total_valid = 0
    total_invalid = 0

    for row_index, row in df.iterrows():
        compound_id = row[args.compound_id_col]
        smiles = row[args.smiles_col]
        protein_seq = row[args.protein_col]

        meta = row.to_dict()

        graph = smiles_to_graph(smiles)
        if graph is None:
            total_invalid += 1
            meta["Predicted_Affinity"] = np.nan
            meta["status"] = "invalid_smiles"
            output_rows.append(meta)
            continue

        try:
            protein_tensor = sequence_to_tensor(
                protein_seq,
                aa_dict=aa_dict,
                max_seq_len=args.max_seq_len,
                vector_dim=args.vector_dim,
                long_seq_mode=args.long_seq_mode,
            )
        except Exception as exc:
            total_invalid += 1
            meta["Predicted_Affinity"] = np.nan
            meta["status"] = f"invalid_protein_sequence: {exc}"
            output_rows.append(meta)
            continue

        graph.target = protein_tensor

        batch_graphs.append(graph)
        batch_meta.append(meta)

        if len(batch_graphs) >= args.batch_size:
            preds = predict_batch(model, batch_graphs, device)
            for m, pred in zip(batch_meta, preds):
                m["Predicted_Affinity"] = float(pred)
                m["status"] = "ok"
                output_rows.append(m)

            total_valid += len(batch_graphs)
            batch_graphs = []
            batch_meta = []

    if batch_graphs:
        preds = predict_batch(model, batch_graphs, device)
        for m, pred in zip(batch_meta, preds):
            m["Predicted_Affinity"] = float(pred)
            m["status"] = "ok"
            output_rows.append(m)

        total_valid += len(batch_graphs)

    output_df = pd.DataFrame(output_rows)

    # Put important columns first when available.
    preferred_cols = [
        args.compound_id_col,
        args.smiles_col,
        args.protein_col,
        "Predicted_Affinity",
        "status",
    ]
    extra_cols = [c for c in output_df.columns if c not in preferred_cols]
    ordered_cols = [c for c in preferred_cols if c in output_df.columns] + extra_cols
    output_df = output_df[ordered_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print("\nPrediction finished.")
    print(f"Total input rows: {len(df)}")
    print(f"Valid predictions: {total_valid}")
    print(f"Invalid rows: {total_invalid}")
    print(f"Saved: {output_path}")


def predict_batch(model, graph_list, device):
    batch = Batch.from_data_list(graph_list).to(device)
    with torch.no_grad():
        preds = model(batch, len(graph_list), device)
    return preds.detach().cpu().numpy().reshape(-1)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run MemGraphDTA affinity prediction from SMILES and protein sequences."
    )

    parser.add_argument("--input", required=True, help="Input CSV file.")
    parser.add_argument("--output", required=True, help="Output CSV file.")
    parser.add_argument("--model", required=True, help="Path to trained model weights.")
    parser.add_argument("--aa_dict", required=True, help="Path to amino_acid_vectors_20dim.pkl.")

    parser.add_argument("--compound_id_col", default="compound_id", help="Column name for compound IDs.")
    parser.add_argument("--smiles_col", default="SMILES", help="Column name for SMILES strings.")
    parser.add_argument("--protein_col", default="protein_sequence", help="Column name for protein sequences.")

    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for prediction.")
    parser.add_argument("--max_seq_len", type=int, default=1020, help="Fixed protein input length.")
    parser.add_argument("--vector_dim", type=int, default=20, help="Amino acid embedding dimension.")
    parser.add_argument(
        "--long_seq_mode",
        choices=["error", "truncate"],
        default="error",
        help=(
            "How to handle protein sequences longer than max_seq_len. "
            "Default is 'error'. Use 'truncate' only if truncation is intended."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device, for example 'cuda:0' or 'cpu'. Default: auto-detect.",
    )

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    run_prediction(args)


if __name__ == "__main__":
    main()
```

