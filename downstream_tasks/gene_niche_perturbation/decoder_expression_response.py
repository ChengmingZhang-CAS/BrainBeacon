"""Summarize paired BrainBeacon Stage 2 decoder predictions by edit status.

Export the baseline and perturbed results from the existing workflow as H5AD.
Save the cell IDs returned by apply_gene_perturbation as a UTF-8 text file,
one cell ID per line. Each input uses var_names for the columns of X_pred.
The reported response is the group mean of log1p(perturbed decoder count)
minus log1p(baseline decoder count), evaluated on the same cells in both files.
"""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import anndata as ad
import numpy as np
from scipy.sparse import issparse


def read_cell_ids(path):
    cell_ids = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not cell_ids or len(set(cell_ids)) != len(cell_ids):
        raise ValueError(f"{path} must contain a nonempty list of unique cell IDs.")
    return cell_ids


def decoder_counts(result, label):
    if not result.obs_names.is_unique or not result.var_names.is_unique:
        raise ValueError(f"{label} must have unique obs_names and var_names.")
    counts = result.obsm.get("X_pred")
    if counts is None or counts.shape != result.shape:
        raise ValueError(f"{label} must have obsm['X_pred'] with one column per entry in var_names.")
    if not (isinstance(counts, np.ndarray) or issparse(counts)) or counts.dtype.kind not in "fiu":
        raise ValueError(f"{label} X_pred must be a numeric matrix.")
    return counts


def mean_log_counts(counts, rows, columns, label):
    sums = np.zeros(counts.shape[1], dtype=np.float64)
    batch_size = max(1, 1_000_000 // counts.shape[1])
    for start in range(0, len(rows), batch_size):
        batch = counts[rows[start : start + batch_size], :]
        if issparse(batch):
            batch = batch.toarray()
        if not np.isfinite(batch).all() or np.any(batch < 0):
            raise ValueError(f"{label} X_pred must contain finite, nonnegative decoder count predictions.")
        sums += np.log1p(batch.astype(np.float64, copy=False)).sum(axis=0)
    return (sums / len(rows))[columns]


def summarize(baseline, perturbed, edited_ids, evaluation_ids=None):
    baseline_counts = decoder_counts(baseline, "Baseline")
    perturbed_counts = decoder_counts(perturbed, "Perturbed")
    if baseline.n_vars == 0 or baseline.n_vars != perturbed.n_vars:
        raise ValueError("Both results must have the same nonempty set of decoder gene IDs.")
    perturbed_columns = perturbed.var_names.get_indexer(baseline.var_names)
    if np.any(perturbed_columns < 0):
        raise ValueError("Both results must have the same decoder gene IDs in var_names.")

    cell_ids = baseline.obs_names if evaluation_ids is None else evaluation_ids
    if evaluation_ids is None and baseline.n_obs != perturbed.n_obs:
        raise ValueError("The cell sets differ. Use --evaluation-cells to select a shared set explicitly.")
    baseline_rows = baseline.obs_names.get_indexer(cell_ids)
    perturbed_rows = perturbed.obs_names.get_indexer(cell_ids)
    if np.any(baseline_rows < 0) or np.any(perturbed_rows < 0):
        raise ValueError("Both results must contain every evaluation cell ID.")
    if np.any(perturbed.obs_names.get_indexer(edited_ids) < 0):
        raise ValueError("The perturbed result must contain every ID in --edited-cells.")

    is_edited = np.isin(cell_ids, edited_ids)
    symbols = baseline.var.get("gene_symbol", [""] * baseline.n_vars)
    summaries = []
    for group, mask in (("edited", is_edited), ("unedited", ~is_edited)):
        n_cells = int(mask.sum())
        if not n_cells:
            continue
        baseline_mean = mean_log_counts(baseline_counts, baseline_rows[mask], slice(None), "Baseline")
        perturbed_mean = mean_log_counts(perturbed_counts, perturbed_rows[mask], perturbed_columns, "Perturbed")
        for gene_id, symbol, before, after in zip(baseline.var_names, symbols, baseline_mean, perturbed_mean):
            summaries.append((group, n_cells, gene_id, symbol, before, after, after - before))
    if not summaries:
        raise ValueError("No evaluation cells were selected.")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("baseline", type=Path, help="Baseline Stage 2 result H5AD with obsm['X_pred'].")
    parser.add_argument("perturbed", type=Path, help="Perturbed Stage 2 result H5AD with obsm['X_pred'].")
    parser.add_argument("--edited-cells", type=Path, required=True, help="Text file with one edited cell ID per line.")
    parser.add_argument("--evaluation-cells", type=Path, help="Text file of evaluation cell IDs (default: all cells).")
    parser.add_argument("--output", type=Path, required=True, help="Path for the new gene-level response CSV.")
    args = parser.parse_args()

    try:
        edited_ids = read_cell_ids(args.edited_cells)
        evaluation_ids = read_cell_ids(args.evaluation_cells) if args.evaluation_cells is not None else None
        with ExitStack() as stack:
            baseline = ad.read_h5ad(args.baseline, backed="r")
            stack.callback(baseline.file.close)
            perturbed = ad.read_h5ad(args.perturbed, backed="r")
            stack.callback(perturbed.file.close)
            summaries = summarize(baseline, perturbed, edited_ids, evaluation_ids)
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "group",
                "n_cells",
                "gene_id",
                "gene_symbol",
                "baseline_mean_log1p",
                "perturbed_mean_log1p",
                "delta_log1p",
            ])
            writer.writerows(summaries)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
