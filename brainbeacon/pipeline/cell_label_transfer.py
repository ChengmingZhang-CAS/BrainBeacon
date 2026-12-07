import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import classification_report, adjusted_rand_score
from scipy import sparse
from scipy.sparse import csr_matrix
from anndata import AnnData

from sklearn.preprocessing import normalize
from brainbeacon.tokenizer import sf_normalize
from brainbeacon.evaluation.label_transfer import label_order

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # for reproducibility with FAISS + CUDA

from typing import Literal
from typing import Dict, List, Optional


def run_knn_voting(
    X_ref: np.ndarray, y_ref: np.ndarray, X_query: np.ndarray,
    method: str = "native",
    K: int = 30,
    metric: str = "euclidean",
    weight_mode: str = "distance",
    unassigned_threshold: float = None,
    device: str = "cpu"
) -> List[str]:
    """Unified KNN voting interface."""
    if method == "native":
        from sklearn.neighbors import KNeighborsClassifier
        knn = KNeighborsClassifier(n_neighbors=K, weights=weight_mode, metric=metric, n_jobs=-1)
        knn.fit(X_ref, y_ref)
        preds = knn.predict(X_query)

        # --- if threshold is enabled, apply unassigned filtering ---
        if unassigned_threshold is not None:
            distances, indices = knn.kneighbors(X_query, n_neighbors=K)
            # --- only use top-T neighbors for threshold ---
            T = max(1, int(np.sqrt(K)))
            distances_T = distances[:, :T]
            sims_T = None

            if metric == "cosine":
                sims_T = 1 - distances_T
            else:
                D_min = distances.min()
                D_max = distances.max()
                sims_T = 1 - (distances_T - D_min) / (D_max - D_min + 1e-8)

            # --- weighted mean similarity for threshold ---
            weights_T = 1.0 / (distances_T + 1e-8)
            weighted_mean_sims = (sims_T * weights_T).sum(axis=1) / weights_T.sum(axis=1)

            preds = np.where(weighted_mean_sims < unassigned_threshold, "unassigned", preds)

            # --- report unassigned ratio ---
            unassigned_count = np.sum(preds == "unassigned")
            ratio_unassigned = unassigned_count / len(preds) * 100
            print(f"Unassigned: {ratio_unassigned:.2f}%  (threshold={unassigned_threshold}, metric={metric}, top-T={T}/{K})")

        return preds

    elif method == "hnsw":
        import hnswlib
        N, dim = X_ref.shape
        space_map = {"euclidean": "l2", "cosine": "cosine", "ip": "ip"}
        index = hnswlib.Index(space=space_map[metric], dim=dim)
        index.init_index(max_elements=N, ef_construction=200, M=16, random_seed=42)
        index.add_items(X_ref, np.arange(N))
        index.set_ef(max(50, K + 10))
        nnIndex, _ = index.knn_query(X_query, k=K)
        preds = pd.DataFrame(np.array(y_ref)[nnIndex]).apply(lambda row: row.value_counts().idxmax(), axis=1).tolist()
        return preds

    elif method == "faiss":
        import faiss
        d = X_ref.shape[1]
        if metric == "euclidean":
            index = faiss.IndexFlatL2(d)
        elif metric == "cosine":
            faiss.normalize_L2(X_ref)
            faiss.normalize_L2(X_query)
            index = faiss.IndexFlatIP(d)
        else:
            raise ValueError(f"Unsupported metric {metric} for FAISS")

        if device == "cuda":
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        index.add(X_ref.astype(np.float32))
        _, nnIndex = index.search(X_query.astype(np.float32), K)
        preds = pd.DataFrame(np.array(y_ref)[nnIndex]).apply(lambda row: row.value_counts().idxmax(), axis=1).tolist()
        return preds

    else:
        raise ValueError(f"Unsupported KNN method: {method}")


def run_prototype_classifier(X_ref: np.ndarray, y_ref: np.ndarray, X_query: np.ndarray, metric: str = "euclidean") -> List[str]:
    """Prototype (Nearest Centroid) classifier."""
    prototypes = {label: X_ref[y_ref == label].mean(axis=0) for label in np.unique(y_ref)}
    labels = list(prototypes.keys())
    centroids = np.vstack(list(prototypes.values()))

    if metric == "cosine":
        centroids = normalize(centroids, norm="l2")
        X_query = normalize(X_query, norm="l2")
        sims = np.dot(X_query, centroids.T)
        pred_idx = sims.argmax(axis=1)
    else:
        dists = np.linalg.norm(X_query[:, None, :] - centroids[None, :, :], axis=2)
        pred_idx = dists.argmin(axis=1)

    return [labels[i] for i in pred_idx]


def run_logreg_classifier(X_ref: np.ndarray, y_ref: np.ndarray, X_query: np.ndarray, max_iter: int = 200, C: float = 1.0) -> List[str]:
    """Logistic Regression classifier."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=max_iter, C=C, n_jobs=-1, multi_class="auto")
    clf.fit(X_ref, y_ref)
    return clf.predict(X_query)

def run_label_transfer(X_ref: np.ndarray, y_ref: np.ndarray, X_query: np.ndarray, method: str, **kwargs) -> List[str]:
    """Dispatcher for different classification methods."""
    if method in ["native", "hnsw", "faiss"]:
        return run_knn_voting(X_ref, y_ref, X_query, method=method, **kwargs)
    elif method == "prototype":
        return run_prototype_classifier(X_ref, y_ref, X_query, metric=kwargs.get("metric", "euclidean"))
    elif method == "logreg":
        return run_logreg_classifier(X_ref, y_ref, X_query, max_iter=kwargs.get("max_iter", 200), C=kwargs.get("C", 1.0))
    else:
        raise ValueError(f"Unsupported method: {method}")


def _as_1d(x):
    return np.asarray(x).ravel()


def _get_gene_values(adata, key):
    if key == "var_names":
        return pd.Series(adata.var_names, dtype="string").fillna("").str.strip().to_numpy()
    if key in adata.var:
        return adata.var[key].astype("string").fillna("").str.strip().to_numpy()
    return None


def valid_homo_value(value):
    text = str(value).strip()
    return text and text.lower() not in {"nan", "none", "null", "-1"}


def build_gene_dict_maps(gene_dict, homo_col="homo_connect_id"):
    """Build species-specific gene-id to homo-group lookup tables from gene_dict."""
    if homo_col not in gene_dict.var:
        raise KeyError(f"gene_dict.var missing '{homo_col}'.")
    var = gene_dict.var.copy()
    if "species" not in var:
        raise KeyError("gene_dict.var must contain species.")
    var["species"] = var["species"].astype(str)

    maps = {}
    for species in sorted(var["species"].str.lower().unique()):
        sub = var[var["species"].str.lower() == species]
        lookup = {}
        value_sources = {"var_names": pd.Series(sub.index.astype(str), index=sub.index)}
        for col in ["ensembl_id", "gene_id", "gene_symbol", "genenames"]:
            if col in sub:
                value_sources[col] = sub[col].astype(str)
        for values in value_sources.values():
            for key, homo in zip(values.astype(str), sub[homo_col].astype(str)):
                key = str(key).strip().upper()
                if key and key.lower() not in {"nan", "none", "null"} and valid_homo_value(homo):
                    lookup.setdefault(key, str(homo).strip())
        maps[species] = lookup
    return maps


def homo_ids_for_adata(adata, species, gene_maps):
    """Map an AnnData var table to homo_connect_id values using multiple gene id columns."""
    values_by_key = {"var_names": _get_gene_values(adata, "var_names")}
    for col in ["ensembl_id", "gene_id", "gene_symbol", "genenames"]:
        values = _get_gene_values(adata, col)
        if values is not None:
            values_by_key[col] = values

    species_key = str(species).lower()
    if species_key not in gene_maps:
        raise KeyError(f"Unsupported species for gene_dict mapping: {species}")
    lookup = gene_maps[species_key]

    homo_ids = np.array([None] * adata.n_vars, dtype=object)
    for idx in range(adata.n_vars):
        for values in values_by_key.values():
            value = str(values[idx]).strip().upper()
            homo = lookup.get(value)
            if homo is not None:
                homo_ids[idx] = homo
                break
    return homo_ids


def annotate_homo_ids(adata, species, gene_maps, homo_col="homo_connect_id"):
    """Return a copy with var[homo_col] filled from existing values or gene_dict maps."""
    if homo_col in adata.var:
        homo_ids = adata.var[homo_col].astype("string").fillna("").str.strip().to_numpy()
        homo_ids = np.asarray([x if valid_homo_value(x) else None for x in homo_ids], dtype=object)
    else:
        homo_ids = homo_ids_for_adata(adata, species, gene_maps)
    out = adata.copy()
    out.var[homo_col] = homo_ids
    return out


def filter_all_by_common_homo(adata_by_name, species_by_name, gene_dict, homo_col="homo_connect_id"):
    """Annotate and filter datasets to homo groups shared by all datasets.

    Genes sharing the same homo group are all retained; the function does not collapse
    many-to-one or many-to-many homolog groups.
    """
    gene_maps = build_gene_dict_maps(gene_dict, homo_col=homo_col)
    annotated = {}
    homo_sets = {}
    for name, adata in adata_by_name.items():
        species = species_by_name[name]
        if isinstance(species, dict):
            species = species["species"]
        out = annotate_homo_ids(adata, species, gene_maps, homo_col=homo_col)
        keep_mapped = np.asarray([x is not None for x in out.var[homo_col].to_numpy()], dtype=bool)
        out = out[:, keep_mapped].copy()
        annotated[name] = out
        homo_sets[name] = set(out.var[homo_col].astype(str))

    common_homo = sorted(set.intersection(*homo_sets.values()))
    if not common_homo:
        raise ValueError("No common homo_connect_id groups across datasets.")
    common_set = set(common_homo)

    aligned = {}
    summary_rows = []
    count_rows = []
    for name, adata in annotated.items():
        before = int(adata_by_name[name].n_vars)
        mapped = int(adata.n_vars)
        keep = adata.var[homo_col].astype(str).isin(common_set).to_numpy()
        out = adata[:, keep].copy()
        aligned[name] = out

        counts = out.var[homo_col].astype(str).value_counts()
        for homo, count in counts.items():
            count_rows.append({"dataset": name, homo_col: homo, "n_genes": int(count)})
        summary_rows.append(
            {
                "dataset": name,
                "n_vars_before_homo": before,
                "n_mapped_homo_genes": mapped,
                "n_unique_homo_mapped": int(len(homo_sets[name])),
                "n_common_homo": int(len(common_homo)),
                "n_vars_after_homo": int(out.n_vars),
            }
        )

    return aligned, pd.DataFrame(summary_rows), pd.DataFrame(count_rows)


def mean_vector_for_adata(adata, gene_dict, mean_matrix):
    """Align a gene_dict mean vector to adata.var_names."""
    mean_by_gene = pd.Series(np.asarray(mean_matrix, dtype=np.float32).ravel(), index=gene_dict.var_names.astype(str))
    mean = pd.Index(adata.var_names.astype(str)).map(mean_by_gene).to_numpy(dtype=np.float32)
    return np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)


def corrected_expression_matrix(adata, mean_vector):
    """Library-size normalize to 1e4 and divide by an aligned gene mean vector."""
    x = adata.X
    if sparse.issparse(x):
        x = sf_normalize(x.astype(np.float32).tocsr())
        inv_mean = np.zeros_like(mean_vector, dtype=np.float32)
        ok = mean_vector > 0
        inv_mean[ok] = 1.0 / mean_vector[ok]
        return x.multiply(inv_mean).tocsr()
    x = sf_normalize(np.asarray(x, dtype=np.float32))
    ok = mean_vector > 0
    x[:, ok] = x[:, ok] / mean_vector[ok][None, :]
    x[:, ~ok] = 0.0
    return x


def homo_profile_matrix_from_expression(adata, x, homo_order, homo_col="homo_connect_id"):
    """Average gene-level expression into a fixed homo-group feature order."""
    homo = adata.var[homo_col].astype(str).to_numpy()
    homo_to_col = {str(h): i for i, h in enumerate(homo_order)}
    row_idx = []
    col_idx = []
    weights = []
    counts = pd.Series(homo).value_counts()
    for gene_idx, homo_id in enumerate(homo):
        col = homo_to_col.get(str(homo_id))
        if col is None:
            continue
        row_idx.append(gene_idx)
        col_idx.append(col)
        weights.append(1.0 / float(counts[homo_id]))
    mapper = sparse.csr_matrix(
        (np.asarray(weights, dtype=np.float32), (row_idx, col_idx)),
        shape=(adata.n_vars, len(homo_order)),
    )
    profile = x @ mapper
    return profile.tocsr() if sparse.issparse(profile) else sparse.csr_matrix(profile)


def corrected_homo_profile_matrix(adata, gene_dict, mean_matrix, homo_order, homo_col="homo_connect_id"):
    """Build cell by homo-group profiles from BB mean-corrected expression.

    When multiple genes map to one homo group, their corrected values are averaged.
    """
    mean_vector = mean_vector_for_adata(adata, gene_dict, mean_matrix)
    x = corrected_expression_matrix(adata, mean_vector)
    return homo_profile_matrix_from_expression(adata, x, homo_order, homo_col=homo_col)


def compute_ref_homo_marker_scores(
    ref,
    label_col,
    available_homo,
    gene_dict,
    mean_matrix,
    topk_per_label,
    min_score=0.0,
    marker_score_mode="second",
    homo_col="homo_connect_id",
):
    """Select subclass marker homo groups from a reference dataset.

    Scores use BB mean-corrected expression. `marker_score_mode="second"` scores
    against the nearest other subclass; `"rest"` scores against all other cells.
    """
    mean_vector = mean_vector_for_adata(ref, gene_dict, mean_matrix)
    x = corrected_expression_matrix(ref, mean_vector)
    labels = ref.obs[label_col].astype(str).to_numpy()
    unique_labels = sorted(pd.unique(labels))
    n_cells = len(labels)
    class_mean_by_label = {}
    rest_mean_by_label = {}

    if sparse.issparse(x):
        total_sum = _as_1d(x.sum(axis=0)).astype(np.float32)
        for label in unique_labels:
            idx = labels == label
            n_in = int(idx.sum())
            n_rest = n_cells - n_in
            if n_in == 0 or n_rest == 0:
                continue
            in_sum = _as_1d(x[idx].sum(axis=0)).astype(np.float32)
            class_mean_by_label[label] = (in_sum / n_in).astype(np.float32, copy=False)
            rest_mean_by_label[label] = ((total_sum - in_sum) / n_rest).astype(np.float32, copy=False)
    else:
        total_sum = x.sum(axis=0, dtype=np.float32)
        for label in unique_labels:
            idx = labels == label
            n_in = int(idx.sum())
            n_rest = n_cells - n_in
            if n_in == 0 or n_rest == 0:
                continue
            in_sum = x[idx].sum(axis=0, dtype=np.float32)
            class_mean_by_label[label] = (in_sum / n_in).astype(np.float32, copy=False)
            rest_mean_by_label[label] = ((total_sum - in_sum) / n_rest).astype(np.float32, copy=False)

    if not class_mean_by_label:
        raise ValueError("No valid labels for marker scoring.")

    marker_labels = list(class_mean_by_label)
    class_mean = np.vstack([class_mean_by_label[label] for label in marker_labels])
    selected_parts = []
    for i, label in enumerate(marker_labels):
        nearest_other = np.zeros(ref.n_vars, dtype=np.float32) if len(marker_labels) == 1 else np.max(np.delete(class_mean, i, axis=0), axis=0)
        margin = (class_mean[i] - nearest_other).astype(np.float32, copy=False)
        rest = (class_mean[i] - rest_mean_by_label[label]).astype(np.float32, copy=False)
        one = pd.DataFrame(
            {
                "gene": ref.var_names.astype(str),
                homo_col: ref.var[homo_col].astype(str).to_numpy(),
                "mean_stereo": mean_vector,
                "marker_score_margin_second": margin,
                "marker_score_vs_rest_mean": rest,
                "marker_label": label,
            }
        )
        one = one[one[homo_col].isin(available_homo)].copy()
        one = one[(one["mean_stereo"] > 0)].copy()
        if marker_score_mode == "second":
            score_col = "marker_score_margin_second"
        elif marker_score_mode == "rest":
            score_col = "marker_score_vs_rest_mean"
        else:
            raise ValueError(f"Unsupported marker_score_mode: {marker_score_mode}")
        one = one[np.isfinite(one[score_col]) & (one[score_col] > float(min_score))].copy()
        one["marker_score_active"] = one[score_col].astype(float)
        one.sort_values(["marker_score_active", "gene"], ascending=[False, True], inplace=True)
        one = one.drop_duplicates(homo_col, keep="first")
        if topk_per_label and topk_per_label > 0:
            one = one.head(topk_per_label).copy()
        one["label_marker_rank"] = np.arange(1, len(one) + 1)
        selected_parts.append(one)

    per_label_selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    if per_label_selected.empty:
        raise ValueError("Per-label marker selection produced no homo groups.")

    per_label_selected.sort_values(["marker_score_active", "gene"], ascending=[False, True], inplace=True)
    group_df = per_label_selected.drop_duplicates(homo_col, keep="first").copy()
    labels_by_homo = per_label_selected.groupby(homo_col)["marker_label"].apply(lambda x: ";".join(sorted(set(map(str, x)))))
    group_df["selected_by_labels"] = group_df[homo_col].map(labels_by_homo).astype(str).to_numpy()
    group_df.sort_values(["marker_score_active", "gene"], ascending=[False, True], inplace=True)
    group_df["homo_group_marker_rank"] = np.arange(1, len(group_df) + 1)
    group_df.rename(
        columns={
            "gene": "top_ref_gene",
            "marker_score_margin_second": "homo_group_marker_score_margin_second",
            "marker_score_vs_rest_mean": "homo_group_marker_score_vs_rest_mean",
            "marker_score_active": "homo_group_marker_score_active",
            "marker_label": "homo_group_marker_best_label",
            "label_marker_rank": "best_label_marker_rank",
        },
        inplace=True,
    )
    return group_df, per_label_selected


def apply_reference_label_space(
    adata_by_key,
    ref_key,
    eval_key,
    label_col,
    mode="shared",
    label_level="label",
    expected_label_uns_keys=("expected_shared_labels", "expected_shared_subclass_labels"),
):
    """Set the transfer reference label universe and SN-evaluable label set.

    `mode="shared"` keeps only labels shared by the reference and evaluator.
    `mode="all"` keeps all reference labels and records the shared labels for
    metrics that require an evaluator-side match.
    """
    if ref_key not in adata_by_key or eval_key not in adata_by_key:
        return adata_by_key, []

    ref_labels = set(adata_by_key[ref_key].obs[label_col].astype(str))
    eval_labels = set(adata_by_key[eval_key].obs[label_col].astype(str))
    shared = label_order(ref_labels & eval_labels)
    if not shared:
        raise ValueError(f"No shared {label_level} labels between {ref_key} and {eval_key}.")

    shared_set = set(shared)
    if mode == "shared":
        for key in [ref_key, eval_key]:
            labels = adata_by_key[key].obs[label_col].astype(str)
            before = int(adata_by_key[key].n_obs)
            adata_by_key[key] = adata_by_key[key][labels.isin(shared_set).to_numpy()].copy()
            print(
                f"[INFO] {key}: restricted to {len(shared)} shared SN {label_level} labels; "
                f"{before} -> {adata_by_key[key].n_obs}."
            )
    elif mode == "all":
        print(
            f"[INFO] ref_label_space=all: kept all {len(ref_labels)} {ref_key} {label_level} labels; "
            f"{len(shared)} labels are evaluable against {eval_key}."
        )
    else:
        raise ValueError(f"Unsupported reference label space mode: {mode}")

    for key in [ref_key, eval_key]:
        for uns_key in expected_label_uns_keys:
            adata_by_key[key].uns[uns_key] = list(shared)
        adata_by_key[key].uns["ref_label_space"] = mode
    return adata_by_key, shared


def combine_hier_homo_marker_selections(parts, homo_col="homo_connect_id"):
    """Merge class-level and subclass-level marker selections."""
    per_label_selected = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if per_label_selected.empty:
        raise ValueError("Hierarchical marker selection produced no homo groups.")

    per_label_selected.sort_values(["marker_score_active", "gene"], ascending=[False, True], inplace=True)
    group_df = per_label_selected.drop_duplicates(homo_col, keep="first").copy()

    def labels_for_group(frame):
        labels = [
            f"{row.marker_level}:{row.marker_label}"
            for row in frame[["marker_level", "marker_label"]].itertuples(index=False)
        ]
        return ";".join(sorted(set(map(str, labels))))

    labels_by_homo = per_label_selected.groupby(homo_col).apply(labels_for_group)
    group_df["selected_by_labels"] = group_df[homo_col].map(labels_by_homo).astype(str).to_numpy()
    group_df.sort_values(["marker_score_active", "gene"], ascending=[False, True], inplace=True)
    group_df["homo_group_marker_rank"] = np.arange(1, len(group_df) + 1)
    group_df.rename(
        columns={
            "gene": "top_ref_gene",
            "marker_score_margin_second": "homo_group_marker_score_margin_second",
            "marker_score_vs_rest_mean": "homo_group_marker_score_vs_rest_mean",
            "marker_score_active": "homo_group_marker_score_active",
            "marker_label": "homo_group_marker_best_label",
            "marker_level": "homo_group_marker_best_level",
            "label_marker_rank": "best_label_marker_rank",
        },
        inplace=True,
    )
    return group_df, per_label_selected


def select_ref_homo_marker_space(
    ref,
    available_homo,
    gene_dict,
    mean_matrix,
    topk_per_label,
    selection_mode="subclass",
    marker_score_mode="second",
    min_score=0.0,
    class_label_col="ref_class_label",
    subclass_label_col="ref_subclass_label",
    homo_col="homo_connect_id",
):
    """Select reference marker homo groups for subclass or hierarchical transfer."""
    if selection_mode == "subclass":
        selected_groups, per_label_selected = compute_ref_homo_marker_scores(
            ref,
            subclass_label_col,
            available_homo,
            gene_dict,
            mean_matrix,
            topk_per_label,
            min_score=min_score,
            marker_score_mode=marker_score_mode,
            homo_col=homo_col,
        )
        per_label_selected["marker_level"] = "subclass"
        return selected_groups, per_label_selected

    if selection_mode != "hier":
        raise ValueError(f"Unsupported marker selection mode: {selection_mode}")

    _, class_selected = compute_ref_homo_marker_scores(
        ref,
        class_label_col,
        available_homo,
        gene_dict,
        mean_matrix,
        topk_per_label,
        min_score=min_score,
        marker_score_mode=marker_score_mode,
        homo_col=homo_col,
    )
    class_selected["marker_level"] = "class"

    subclass_parts = []
    class_labels = ref.obs[class_label_col].astype(str)
    for class_label in sorted(pd.unique(class_labels)):
        mask = (class_labels == class_label).to_numpy()
        subclass_labels = ref.obs.loc[mask, subclass_label_col].astype(str)
        if subclass_labels.nunique() < 2:
            continue
        _, one_subclass_selected = compute_ref_homo_marker_scores(
            ref[mask].copy(),
            subclass_label_col,
            available_homo,
            gene_dict,
            mean_matrix,
            topk_per_label,
            min_score=min_score,
            marker_score_mode=marker_score_mode,
            homo_col=homo_col,
        )
        one_subclass_selected["marker_level"] = "subclass"
        one_subclass_selected["parent_class_label"] = str(class_label)
        subclass_parts.append(one_subclass_selected)

    return combine_hier_homo_marker_selections([class_selected] + subclass_parts, homo_col=homo_col)


def sample_cells_by_label(adata, label_col, max_cells_per_label, seed=0):
    """Randomly cap cells per label and return (adata_subset, n_dropped)."""
    if not max_cells_per_label or max_cells_per_label <= 0:
        return adata, 0
    if label_col not in adata.obs:
        return adata, 0
    labels = adata.obs[label_col].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    keep_idx = []
    for label in sorted(pd.unique(labels)):
        idx = np.where(labels == label)[0]
        if len(idx) > max_cells_per_label:
            idx = rng.choice(idx, size=max_cells_per_label, replace=False)
        keep_idx.extend(idx.tolist())
    keep_idx = np.asarray(sorted(keep_idx), dtype=int)
    return adata[keep_idx].copy(), int(adata.n_obs - len(keep_idx))


def sample_cells_by_fraction(adata, fraction, seed=0):
    """Randomly sample a fraction of cells and return (adata_subset, n_dropped)."""
    fraction = float(fraction)
    if fraction <= 0 or fraction > 1:
        raise ValueError("fraction must be in (0, 1].")
    if fraction >= 1:
        return adata, 0
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(adata.n_obs * fraction)))
    keep_idx = np.sort(rng.choice(adata.n_obs, size=n_keep, replace=False))
    return adata[keep_idx].copy(), int(adata.n_obs - len(keep_idx))


def build_marker_dict(csv_path, class_col="SubClass", cutoff=1.0, top_n=None):
    """
    Build marker dict {class: {gene: logFC}} directly from marker CSV.
    """
    df_marker = pd.read_csv(csv_path, index_col=0)
    df_marker = df_marker[df_marker["avg_log2FC"] > cutoff]

    marker_dict = {}
    for cls, df_cls in df_marker.groupby(class_col):
        if top_n is not None:
            df_cls = df_cls.sort_values("avg_log2FC", ascending=False).head(top_n)
        marker_dict[cls] = dict(zip(df_cls["gene"], df_cls["avg_log2FC"]))
    counts = {cls: len(genes) for cls, genes in marker_dict.items()}
    all_counts = list(counts.values())
    print(
        f"[INFO] Marker gene stats: min={min(all_counts)}, max={max(all_counts)}, mean={np.mean(all_counts):.1f}, total_classes={len(all_counts)}")

    assert len(marker_dict) > 0, f"[ERROR] No valid markers found in {csv_path}"
    return marker_dict

def manual_spatial_smooth(
    adata: AnnData,
    n_neighbors: int = 6,
    layer_key: str = 'smoothed',
    spatial_key: str = 'spatial',
    inplace: bool = True,
    sigma_mode: str = "median",   # "median", "mean", "fixed"
    fixed_sigma: float = 50.0,    # only if sigma_mode="fixed"
) -> Optional[np.ndarray]:
    """
    Spatial smoothing with Gaussian kernel.
    sigma_mode:
        - "median": median neighbor distance
        - "mean": mean neighbor distance
        - "fixed": user-defined fixed_sigma
    """
    if spatial_key not in adata.obsm:
        raise KeyError(f"{spatial_key} not found in adata.obsm.")

    n_spots = adata.n_obs
    X = adata.X

    # Build KNN graph
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, algorithm='ball_tree')
    nn.fit(adata.obsm[spatial_key])
    dists, indices = nn.kneighbors(adata.obsm[spatial_key])

    # Choose sigma
    if sigma_mode == "median":
        sigma = np.median(dists[:, 1:].flatten())
    elif sigma_mode == "mean":
        sigma = np.mean(dists[:, 1:].flatten())
    elif sigma_mode == "fixed":
        sigma = fixed_sigma
    else:
        raise ValueError("sigma_mode must be 'median', 'mean', or 'fixed'.")

    # Gaussian weights
    rows = np.repeat(np.arange(n_spots), n_neighbors + 1)
    cols = indices.flatten()
    weights = np.exp(- (dists.flatten() ** 2) / (2 * sigma ** 2))

    # Row normalize
    A = csr_matrix((weights, (rows, cols)), shape=(n_spots, n_spots))
    row_sums = np.array(A.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1
    normA = csr_matrix((1.0 / row_sums, (np.arange(n_spots), np.arange(n_spots))), shape=(n_spots, n_spots))
    smoothed_X = (normA @ A) @ X

    if inplace:
        adata.layers[layer_key] = smoothed_X
        return None
    else:
        return smoothed_X


# helper: make HVG mask and merge with add_genes BEFORE slicing
def apply_hvg_with_add(
        adata_full: AnnData,
        n_top: int,
        add_genes_list: Optional[List[str]],
        prefer_target_gene: bool,
        hvg_flavor: str = "seurat_v3",
) -> AnnData:
    tmp = adata_full.copy()
    if hvg_flavor == "seurat_v3":
        # seurat_v3 expects raw counts / count-like input
        sc.pp.highly_variable_genes(tmp, n_top_genes=n_top, flavor="seurat_v3")

    elif hvg_flavor == "seurat":
        # seurat expects log-normalized input
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
        sc.pp.highly_variable_genes(tmp, n_top_genes=n_top, flavor="seurat")
    else:
        raise ValueError(f"Unsupported hvg_flavor: {hvg_flavor}")

    hvg_mask = tmp.var.highly_variable.copy()

    if add_genes_list:
        gene_col = "target_gene" if (prefer_target_gene and "target_gene" in tmp.var.columns) else "genenames"
        extra_mask = tmp.var[gene_col].isin(add_genes_list).fillna(False)

        if extra_mask.any():
            newly_added = int((extra_mask & ~hvg_mask).sum())
            total_hits = int(extra_mask.sum())
            keep_mask = hvg_mask | extra_mask
            print(
                f"[INFO] Forcing {newly_added} newly added genes "
                f"(total hits={total_hits}, col={gene_col})"
            )
        else:
            keep_mask = hvg_mask
            print("[WARN] None of the add_genes were found in this namespace; HVG unchanged.")
    else:
        keep_mask = hvg_mask

    return adata_full[:, keep_mask].copy()

def flatten_prior_marker_genes(prior_marker_dict):
    """Flatten all prior marker genes for HVG forcing."""
    if prior_marker_dict is None:
        return []

    genes = []
    for marker_genes in prior_marker_dict.values():
        if isinstance(marker_genes, dict):
            genes.extend(marker_genes.keys())
        else:
            genes.extend(marker_genes)

    return sorted(set(map(str, genes)))


def build_marker_df_from_adata(
    adata: sc.AnnData,
    label_col: str,
    cutoff: float = 0.5,
    top_n: int = 50,
    gene_col: str = "genenames",
    method: str = "wilcoxon",
    prior_marker_dict: Optional[dict] = None,
    global_marker_key: str = "global",
) -> pd.DataFrame:
    """
    Build marker dataframe from AnnData before HVG selection.

    Auto markers are selected by DE ranking.
    Class-specific prior markers are merged using real positive logFC.
    Global prior markers are skipped here and only used for HVG forcing.

    Returns a long-format dataframe with columns:
        class, gene, scores, logfoldchange, pvals, pvals_adj, rank, weight, source
    """
    if label_col not in adata.obs.columns:
        raise KeyError(f"{label_col} not found in adata.obs.")

    tmp = adata.copy()

    if gene_col in tmp.var.columns:
        tmp.var_names = tmp.var[gene_col].astype(str)
        tmp.var_names_make_unique()
    else:
        tmp.var_names = tmp.var_names.astype(str)
        tmp.var_names_make_unique()

    tmp.obs[label_col] = tmp.obs[label_col].astype(str).astype("category")

    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)

    sc.tl.rank_genes_groups(
        tmp,
        groupby=label_col,
        method=method,
        use_raw=False,
        n_genes=tmp.n_vars,
    )

    df_all = sc.get.rank_genes_groups_df(tmp, group=None).copy()
    df_all = df_all.rename(
        columns={
            "group": "class",
            "names": "gene",
            "logfoldchanges": "logfoldchange",
        }
    )
    df_all["class"] = df_all["class"].astype(str)
    df_all["gene"] = df_all["gene"].astype(str)

    df_marker = df_all[df_all["logfoldchange"] > cutoff].copy()
    df_marker = df_marker.sort_values(["class", "scores"], ascending=[True, False])
    df_marker["rank"] = df_marker.groupby("class").cumcount() + 1

    if top_n is not None:
        df_marker = df_marker[df_marker["rank"] <= top_n].copy()

    df_marker["source"] = "auto"

    if prior_marker_dict is not None:
        prior_rows = []
        skipped = 0

        for cls, marker_genes in prior_marker_dict.items():
            cls = str(cls)
            if cls == global_marker_key:
                continue

            genes = list(marker_genes.keys()) if isinstance(marker_genes, dict) else list(marker_genes)

            for gene in genes:
                gene = str(gene)
                matched = df_all[(df_all["class"] == cls) & (df_all["gene"] == gene)]

                if len(matched) == 0:
                    skipped += 1
                    continue

                row = matched.iloc[0].copy()
                logfc = float(row["logfoldchange"])

                if not np.isfinite(logfc) or logfc <= 0:
                    skipped += 1
                    continue

                row["source"] = "prior"
                prior_rows.append(row)

        if prior_rows:
            df_prior = pd.DataFrame(prior_rows)
            df_marker = pd.concat([df_marker, df_prior], axis=0, ignore_index=True)
            df_marker = (
                df_marker
                .sort_values(["class", "source", "logfoldchange"], ascending=[True, True, False])
                .drop_duplicates(subset=["class", "gene"], keep="first")
                .copy()
            )

        print(f"[INFO] Prior markers merged into marker_df: {len(prior_rows)}")
        if skipped > 0:
            print(f"[WARN] Prior markers skipped from marker_df: {skipped}")

    df_marker["weight"] = df_marker["logfoldchange"].astype(float).clip(lower=cutoff, upper=5.0)
    df_marker = df_marker.sort_values(["class", "source", "weight"], ascending=[True, True, False]).copy()
    df_marker["rank"] = df_marker.groupby("class").cumcount() + 1
    df_marker = df_marker.reset_index(drop=True)

    counts = df_marker.groupby("class").size()
    if len(counts) == 0:
        raise ValueError(
            "No marker genes were found. "
            "Try lowering marker_cutoff or checking label_col."
        )

    print(
        f"[INFO] Marker gene stats: "
        f"min={counts.min()}, max={counts.max()}, "
        f"mean={counts.mean():.1f}, total_classes={len(counts)}"
    )

    print(f"[INFO] Marker source counts: {df_marker['source'].value_counts().to_dict()}")

    return df_marker


def preprocess_one_adata(
    adata: AnnData,
    info: Dict,
    n_hvg: int,
    target_species: str = "macaque",
    convert_id: bool = True,
    smooth_st: bool = True,
    smooth_k: int = 25,
    use_marker: bool = False,
    add_marker_genes: bool = False,
    marker_label_col: Optional[str] = None,
    marker_topn: int = 50,
    marker_cutoff: float = 0.5,
    marker_gene_col: str = "genenames",
    add_genes: Optional[List[str]] = None,
    hvg_flavor: str = "seurat",
    homology_df: Optional[pd.DataFrame] = None,
    prior_marker_dict: Optional[dict] = None,
    global_marker_key: str = "global",
) -> AnnData:
    """Preprocess a single AnnData with optional smoothing, ID conversion, HVG, and forcing extra genes into HVG set."""
    print(f"[INFO] Preprocessing {info['data_name']}...")
    adata.obs_names = adata.obs_names.astype(str)
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()

    # 1) ensure gene name column
    if "genenames" not in adata.var.columns:
        adata.var["genenames"] = adata.var["gene_symbol"]

    # 2) spatial coords
    if "spatial" in adata.obsm:
        adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=float)
        print(f"[INFO] Spatial coordinates already exist in {info['data_name']}.")
    elif info["assay"] == "snrna":
        print(f"[INFO] {info['data_name']} is snRNA-seq. Skip spatial coordinate setup.")
    else:
        if "rx" in adata.obs.columns and "ry" in adata.obs.columns:
            adata.obsm["spatial"] = adata.obs[["rx", "ry"]].values.astype(float)
            print(f"[INFO] Spatial coordinates added from rx/ry for {info['data_name']}.")
        elif "x" in adata.obs.columns and "y" in adata.obs.columns:
            adata.obsm["spatial"] = adata.obs[["x", "y"]].values.astype(float)
            print(f"[INFO] Spatial coordinates added from x/y for {info['data_name']}.")
        elif "coor_x" in adata.obs.columns and "coor_y" in adata.obs.columns:
            adata.obsm["spatial"] = adata.obs[["coor_x", "coor_y"]].values.astype(float)
            print(f"[INFO] Spatial coordinates added from coor_x/coor_y for {info['data_name']}.")
        else:
            warnings.warn(f"Spatial coordinates not found for {info['data_name']}. Skipping smoothing.")

    if "spatial" in adata.obsm:
        adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=float)
        valid_idx = ~np.isnan(adata.obsm["spatial"]).any(axis=1)
        adata = adata[valid_idx].copy()

    # 3) optional spatial smoothing before HVG
    if smooth_st and info["assay"] != "snrna" and "spatial" in adata.obsm:
        manual_spatial_smooth(adata, layer_key="smooth", n_neighbors=smooth_k)
        adata.X = adata.layers["smooth"]

    # Light QC
    min_gene_threshold = 0.01
    dynamic_min_genes = min(200, int(adata.n_vars * min_gene_threshold))
    dynamic_min_genes = max(dynamic_min_genes, 1)
    print(f"[INFO] Using min_genes={dynamic_min_genes} (based on {adata.n_vars} genes)")
    sc.pp.filter_cells(adata, min_genes=dynamic_min_genes)
    sc.pp.filter_genes(adata, min_cells=3)

    marker_genes = []

    # 4) optional auto marker calculation before HVG
    if use_marker:
        if marker_label_col is None:
            raise ValueError("marker_label_col must be provided when use_marker=True.")

        # Prior markers are merged into marker_df only when add_marker_genes=True.
        marker_prior_dict = prior_marker_dict if add_marker_genes else None

        marker_df = build_marker_df_from_adata(
            adata,
            label_col=marker_label_col,
            cutoff=marker_cutoff,
            top_n=marker_topn,
            gene_col=marker_gene_col,
            prior_marker_dict=marker_prior_dict,
            global_marker_key=global_marker_key,
        )
        adata.uns["marker_df"] = marker_df

        # marker_df genes are sampling marker genes and should be kept once computed.
        marker_genes = marker_df["gene"].astype(str).unique().tolist()
        if add_genes is None:
            add_genes = marker_genes
        else:
            add_genes = sorted(set(map(str, add_genes)) | set(marker_genes))

        print(f"[INFO] Added marker_df genes for HVG forcing: {len(marker_genes)}")

    # 5) optional prior marker genes forcing into HVG
    if add_marker_genes:
        prior_genes = flatten_prior_marker_genes(prior_marker_dict)

        if len(prior_genes) > 0:
            if add_genes is None:
                add_genes = prior_genes
            else:
                add_genes = sorted(set(map(str, add_genes)) | set(prior_genes))

            print(f"[INFO] Added prior marker genes for HVG forcing: {len(prior_genes)}")
        else:
            print("[INFO] add_marker_genes=True, but no prior marker genes were available for HVG forcing.")

    # 6) same-species or no-conversion branch
    if info["species"] == target_species or not convert_id:
        if info["species"] != target_species and not convert_id and add_genes:
            warnings.warn("[WARN] convert_id=False and species differ from target; add_genes may not match current gene namespace.")

        if not convert_id:
            # Ensure Ensembl IDs for BrainBeacon input
            if not adata.var_names.str.startswith("ENS").all():
                print(f"[WARN] {info['data_name']} gene IDs not in Ensembl format, running ensure_ensembl_ids()...")
                from brainbeacon.tokenizer import ensure_ensembl_ids
                adata = ensure_ensembl_ids(adata, species=info["species"])

        adata.var_names_make_unique()
        adata = apply_hvg_with_add(
            adata,
            n_hvg,
            add_genes,
            hvg_flavor=hvg_flavor,
            prefer_target_gene=False,
        )
        adata.obs_names_make_unique()
        return adata

    # 7) cross-species branch: map homologs first, then HVG + add_genes in target namespace
    adata = map_homologs(
        adata,
        homology_df,
        source_species=info["species"],
        target_species=target_species,
        source_gene_col="genenames",
    )

    species_list = ["macaque", "marmoset", "human", "mouse"]
    if target_species in species_list:
        from brainbeacon.tokenizer import ensure_ensembl_ids
        adata = ensure_ensembl_ids(adata, species=target_species)
    else:
        warnings.warn(f"Unknown species '{target_species}'. Skipping Ensembl ID conversion.")

    adata = adata[:, ~adata.var["genenames"].duplicated()].copy()
    adata = apply_hvg_with_add(
        adata,
        n_hvg,
        add_genes,
        hvg_flavor=hvg_flavor,
        prefer_target_gene=True,
    )
    adata.obs_names_make_unique()
    return adata


def marker_df_to_dict(marker_df, class_col="class", gene_col="gene", weight_col="weight"):
    if marker_df is None or marker_df.empty:
        return None
    required_cols = {class_col, gene_col, weight_col}
    missing_cols = required_cols - set(marker_df.columns)
    if missing_cols:
        raise KeyError(f"marker_df missing required columns: {missing_cols}")
    return {
        str(cls): dict(zip(df_cls[gene_col].astype(str), df_cls[weight_col].astype(float)))
        for cls, df_cls in marker_df.groupby(class_col)
    }

def align_ref_query_genes(
    adata_ref,
    adata_query,
    mode="gene",
    gene_dict=None,
    homo_col="homo_connect_id",
):
    """
    Align reference and query genes by direct gene intersection or shared homologous groups.

    Parameters
    ----------
    adata_ref : AnnData
        Reference AnnData after preprocessing.
    adata_query : AnnData
        Query AnnData after preprocessing.
    mode : str
        "gene": direct gene intersection using var_names.
        "homo": homo group intersection using gene_dict.var.index and gene_dict.var[homo_col].
    gene_dict : AnnData, optional
        Gene dictionary AnnData. Required when mode="homo".
    homo_col : str
        Column name in gene_dict.var for homologous group IDs.

    Returns
    -------
    adata_ref : AnnData
        Filtered reference AnnData.
    adata_query : AnnData
        Filtered query AnnData.
    align_info : dict
        Minimal alignment summary for debugging.
    """
    mode = str(mode).lower()
    n_ref_before = adata_ref.n_vars
    n_query_before = adata_query.n_vars

    if mode == "gene":
        common_genes = adata_ref.var_names.intersection(adata_query.var_names)

        align_info = {
            "mode": "gene",
            "n_ref_before": n_ref_before,
            "n_query_before": n_query_before,
            "n_common_genes": len(common_genes),
            "n_ref_after": len(common_genes),
            "n_query_after": len(common_genes),
        }

        print(
            f"[INFO] Gene alignment mode=gene | "
            f"ref {n_ref_before}->{len(common_genes)}, "
            f"query {n_query_before}->{len(common_genes)}, "
            f"common_genes={len(common_genes)}"
        )

        return adata_ref[:, common_genes].copy(), adata_query[:, common_genes].copy(), align_info

    if mode == "homo":
        if gene_dict is None:
            raise ValueError("gene_dict is required when mode='homo'.")
        if homo_col not in gene_dict.var.columns:
            raise KeyError(f"'{homo_col}' not found in gene_dict.var.")

        gene_dict_var = gene_dict.var

        # Strict mode: only use gene_dict.var.index as the gene ID key.
        gene_to_homo = {
            str(gene): homo
            for gene, homo in gene_dict_var[homo_col].items()
            if not pd.isna(homo)
        }

        ref_gene_to_homo = {
            str(g): gene_to_homo[str(g)]
            for g in adata_ref.var_names
            if str(g) in gene_to_homo
        }

        query_gene_to_homo = {
            str(g): gene_to_homo[str(g)]
            for g in adata_query.var_names
            if str(g) in gene_to_homo
        }

        common_homo = set(ref_gene_to_homo.values()).intersection(set(query_gene_to_homo.values()))

        ref_keep = [
            g
            for g in adata_ref.var_names
            if ref_gene_to_homo.get(str(g)) in common_homo
        ]

        query_keep = [
            g
            for g in adata_query.var_names
            if query_gene_to_homo.get(str(g)) in common_homo
        ]

        align_info = {
            "mode": "homo",
            "homo_col": homo_col,
            "n_ref_before": n_ref_before,
            "n_query_before": n_query_before,
            "n_ref_mapped": len(ref_gene_to_homo),
            "n_query_mapped": len(query_gene_to_homo),
            "n_common_homo": len(common_homo),
            "n_ref_after": len(ref_keep),
            "n_query_after": len(query_keep),
        }

        print(
            f"[INFO] Gene alignment mode=homo | "
            f"ref {n_ref_before}->{len(ref_keep)} mapped={len(ref_gene_to_homo)}, "
            f"query {n_query_before}->{len(query_keep)} mapped={len(query_gene_to_homo)}, "
            f"common_homo={len(common_homo)}"
        )

        return adata_ref[:, ref_keep].copy(), adata_query[:, query_keep].copy(), align_info

    raise ValueError("Unsupported mode. Expected mode='gene' or mode='homo'.")

def align_ref_query_list_genes(
    adata_ref,
    adata_query_list,
    mode="homo",
    gene_dict=None,
    query_names=None,
    homo_col="homo_connect_id",
):
    """
    Align one reference AnnData and multiple query AnnData objects to a shared gene/homo space.

    mode="gene":
        Keep genes shared by ref and all queries using var_names intersection.

    mode="homo":
        Keep genes whose homo_connect_id is shared by ref and all queries.
        This avoids over-restricting cross-species data by direct var_names intersection.

    Parameters
    ----------
    adata_ref : AnnData
        Reference AnnData.
    adata_query_list : list[AnnData]
        Query AnnData objects.
    mode : str
        "gene" or "homo".
    gene_dict : AnnData or None
        Gene dictionary used when mode="homo".
    query_names : list[str] or None
        Names of query datasets for logging and align_info.
    homo_col : str
        Column name in gene_dict.var for homologous group IDs.

    Returns
    -------
    adata_ref : AnnData
        Aligned reference AnnData.
    aligned_query_list : list[AnnData]
        Aligned query AnnData objects.
    align_info : dict
        Alignment information.
    """
    if not isinstance(adata_query_list, (list, tuple)):
        raise TypeError("adata_query_list must be a list or tuple of AnnData objects.")

    if len(adata_query_list) == 0:
        raise ValueError("adata_query_list must contain at least one query AnnData.")

    if query_names is None:
        query_names = [f"query_{i}" for i in range(len(adata_query_list))]

    if len(query_names) != len(adata_query_list):
        raise ValueError(
            f"query_names and adata_query_list must have the same length, "
            f"got {len(query_names)} and {len(adata_query_list)}."
        )

    mode = str(mode).lower()
    all_names = ["ref"] + list(query_names)
    all_adata = [adata_ref] + list(adata_query_list)
    n_vars_before = {name: int(adata.n_vars) for name, adata in zip(all_names, all_adata)}

    if mode == "gene":
        common_genes = adata_ref.var_names.copy()

        for adata_query in adata_query_list:
            common_genes = common_genes.intersection(adata_query.var_names)

        if len(common_genes) == 0:
            raise ValueError("No common genes remain after multi-query gene alignment.")

        adata_ref = adata_ref[:, common_genes].copy()
        aligned_query_list = [
            adata_query[:, common_genes].copy()
            for adata_query in adata_query_list
        ]

        align_info = {
            "mode": "gene",
            "n_queries": len(aligned_query_list),
            "query_names": list(query_names),
            "n_vars_before": n_vars_before,
            "n_common_genes": int(len(common_genes)),
            "n_vars_after": {
                name: int(adata.n_vars)
                for name, adata in zip(all_names, [adata_ref] + aligned_query_list)
            },
        }

        print(
            f"[INFO] Multi-query gene alignment mode=gene | "
            f"common_genes={len(common_genes)}"
        )

        return adata_ref, aligned_query_list, align_info

    if mode == "homo":
        if gene_dict is None:
            raise ValueError("gene_dict is required when mode='homo'.")

        if homo_col not in gene_dict.var.columns:
            raise KeyError(f"'{homo_col}' not found in gene_dict.var.")

        gene_to_homo = {
            str(gene): homo
            for gene, homo in gene_dict.var[homo_col].items()
            if not pd.isna(homo)
        }

        adata_gene_to_homo_list = []
        adata_homo_sets = []

        for adata in all_adata:
            gene_to_homo_this = {
                str(g): gene_to_homo[str(g)]
                for g in adata.var_names
                if str(g) in gene_to_homo
            }
            adata_gene_to_homo_list.append(gene_to_homo_this)
            adata_homo_sets.append(set(gene_to_homo_this.values()))

        common_homo = set.intersection(*adata_homo_sets)

        if len(common_homo) == 0:
            raise ValueError("No common homo groups remain after multi-query homo alignment.")

        aligned_adata_list = []
        n_mapped = {}
        n_vars_after = {}
        n_unique_homo_after = {}

        for name, adata, gene_to_homo_this in zip(all_names, all_adata, adata_gene_to_homo_list):
            keep_genes = [
                g
                for g in adata.var_names
                if gene_to_homo_this.get(str(g)) in common_homo
            ]

            aligned = adata[:, keep_genes].copy()
            aligned_adata_list.append(aligned)

            kept_homo = {
                gene_to_homo_this[str(g)]
                for g in keep_genes
                if str(g) in gene_to_homo_this
            }

            n_mapped[name] = int(len(gene_to_homo_this))
            n_vars_after[name] = int(aligned.n_vars)
            n_unique_homo_after[name] = int(len(kept_homo))

        adata_ref = aligned_adata_list[0]
        aligned_query_list = aligned_adata_list[1:]

        align_info = {
            "mode": "homo",
            "homo_col": homo_col,
            "n_queries": len(aligned_query_list),
            "query_names": list(query_names),
            "n_vars_before": n_vars_before,
            "n_mapped": n_mapped,
            "n_common_homo": int(len(common_homo)),
            "n_vars_after": n_vars_after,
            "n_unique_homo_after": n_unique_homo_after,
        }

        print(
            f"[INFO] Multi-query gene alignment mode=homo | "
            f"common_homo={len(common_homo)}, "
            f"n_vars_after={n_vars_after}"
        )

        return adata_ref, aligned_query_list, align_info

    raise ValueError("Unsupported mode. Expected mode='gene' or mode='homo'.")


def map_homologs(
    adata: sc.AnnData,
    homology_df: pd.DataFrame,
    source_species: Literal['human', 'macaque', 'marmoset', 'mouse'],
    target_species: Literal['human', 'macaque', 'marmoset', 'mouse'],
    source_gene_col: str,
    delete_tmp: bool = False,
) -> sc.AnnData:
    # Step 0: same species, just return a copy
    if source_species == target_species:
        print("[WARNING] Source and target species are the same. Returning a copy.")
        return adata.copy()

    # Step 1: pick source/target columns from homology table
    species_to_col = {
        'human': 'humanGene',
        'macaque': 'macaqueGene',
        'marmoset': 'marmosetGene',
        'mouse': 'mouseGene'
    }
    source_col_map = species_to_col[source_species]
    target_col_map = species_to_col[target_species]
    print(f"[INFO] Mapping from {source_species} → {target_species}")

    homology_map_clean = homology_df[[source_col_map, target_col_map]].dropna()
    homology_map_clean = homology_map_clean.drop_duplicates(subset=[source_col_map], keep='first')
    homology_map_clean = homology_map_clean.drop_duplicates(subset=[target_col_map], keep='first')

    mapping_dict = pd.Series(
        homology_map_clean[target_col_map].values,
        index=homology_map_clean[source_col_map]
    ).to_dict()
    print(f"[INFO] Created mapping for {len(mapping_dict)} genes.")

    if source_gene_col == 'index':
        source_genes = adata.var.index
    else:
        if source_gene_col not in adata.var.columns:
            raise ValueError(f"[ERROR] Column {source_gene_col} not found in var.")
        source_genes = adata.var[source_gene_col]

    # Step 2: keep only mappable genes
    mappable_mask = source_genes.isin(mapping_dict.keys())
    adata_mappable = adata[:, mappable_mask].copy()
    print(f"[INFO] Found {adata_mappable.n_vars} mappable genes.")

    # Step 3: map to target gene names
    if source_gene_col == 'index':
        target_genes = adata_mappable.var.index.map(mapping_dict)
    else:
        target_genes = adata_mappable.var[source_gene_col].map(mapping_dict)

    non_null_mask = target_genes.notna()
    if not non_null_mask.all():
        print(f"[WARN] Dropping {(~non_null_mask).sum()} unmapped genes.")
        adata_mappable = adata_mappable[:, non_null_mask].copy()
        target_genes = target_genes[non_null_mask]

    adata_mappable.var['target_gene'] = target_genes

    # Step 4: handle duplicates
    if adata_mappable.var['target_gene'].duplicated().any():
        print("[INFO] Duplicate mappings found. Aggregating by summing counts.")
        grouped = adata_mappable.to_df().groupby(adata_mappable.var['target_gene'], axis=1).sum()

        new_var = adata_mappable.var.drop_duplicates(subset=['target_gene'], keep='first')
        new_var = new_var.set_index('target_gene')
        new_var = new_var.reindex(index=grouped.columns)

        # --- rebuild AnnData but keep obs/obsm/uns ---
        adata_final = sc.AnnData(
            X=grouped.values,
            obs=adata_mappable.obs.copy(),
            var=new_var.copy()
        )
        adata_final.obsm = adata_mappable.obsm.copy()
        adata_final.uns = adata_mappable.uns.copy()
        adata_final.var_names = grouped.columns.tolist()

    else:
        print("[INFO] All mappings unique. No aggregation needed.")
        adata_final = adata_mappable.copy()
        adata_final.var.index = adata_final.var['target_gene']
        adata_final.var_names = adata_final.var['target_gene'].tolist()

    if 'target_gene' in adata_final.var.columns and delete_tmp:
        adata_final.var = adata_final.var.drop(columns=['target_gene'])

    print(f"[INFO] Mapping complete. Final AnnData has {adata_final.n_vars} genes.")
    return adata_final


def compute_marker_scores(adata, cells, marker_dict_cls, gene_col="genenames"):
    """
    Compute weighted marker scores for a set of cells.
    Steps: normalize library size, log1p, then aggregate marker genes.
    """
    # Map gene names to indices
    var_genes = adata.var[gene_col].values
    gene_to_idx = {g: i for i, g in enumerate(var_genes)}

    # Get cell × gene matrix
    X_all = adata[cells, :].X
    if not isinstance(X_all, np.ndarray):
        X_all = X_all.toarray()

    # Library size normalization
    libsize = X_all.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    X_all = X_all / libsize * 1e4

    # Log1p
    X_all = np.log1p(X_all)

    # Select marker genes present in adata
    valid = [(gene_to_idx[g], w) for g, w in marker_dict_cls.items() if g in gene_to_idx]
    if not valid:
        return np.zeros(len(cells), dtype=np.float32)

    idx, w = zip(*valid)
    X = X_all[:, list(idx)]  # take only marker genes
    w = np.array(w, dtype=np.float32)

    # Weighted average score
    scores = (X * w).sum(axis=1) / (w.sum() + 1e-8)
    return scores


def subsample_adata(
    adata: sc.AnnData,
    class_col: str,
    mode: str,
    min_cells_per_class: int,
    rate: float,
    alpha: float,
    marker_dict: dict = None,
    pool_factor: int = 1,
    oversample_dict: dict = None,
) -> sc.AnnData:
    """Subsamples an AnnData object based on the specified mode.
    If marker_dict is provided, cells are ranked by marker scores instead of random sampling.
    """
    if mode == "none":
        return adata

    print(f"[INFO] ref: Subsampling with mode='{mode}' "
          f"{'(marker-guided)' if marker_dict is not None else '(random)'}")

    sampled_idx = []

    if mode == "fix":
        for cls, df_cls in adata.obs.groupby(class_col):
            n_target = min(min_cells_per_class, len(df_cls))
            if oversample_dict and cls in oversample_dict:
                factor = oversample_dict[cls]
                n_target = min(len(df_cls), n_target * factor)
                print(f"[INFO] Oversampling {cls}: factor={factor}, target={n_target}")

            if marker_dict is not None and cls in marker_dict:
                scores = compute_marker_scores(adata, df_cls.index, marker_dict[cls])
                df_cls = df_cls.copy()
                df_cls["marker_score"] = scores

                n_pool = min(len(df_cls), n_target * pool_factor)
                candidates = df_cls.nlargest(n_pool, "marker_score")
                top_cells = candidates.sample(n=n_target, random_state=42).index
            else:
                top_cells = df_cls.sample(n=n_target, random_state=42).index
            sampled_idx.extend(top_cells)

    elif mode == "prop":
        N = len(adata)
        class_sizes = adata.obs[class_col].value_counts()
        weights = (class_sizes / N) ** alpha
        weights = weights / weights.sum()

        for cls, df_cls in adata.obs.groupby(class_col):
            n_target = int(weights[cls] * N * rate)
            n_target = min(n_target, len(df_cls))
            if oversample_dict and cls in oversample_dict:
                factor = oversample_dict[cls]
                n_target = min(len(df_cls), n_target * factor)
                print(f"[INFO] Oversampling {cls}: factor={factor}, target={n_target}")

            if marker_dict is not None and cls in marker_dict:
                scores = compute_marker_scores(adata, df_cls.index, marker_dict[cls])
                df_cls = df_cls.copy()
                df_cls["marker_score"] = scores
                n_pool = min(len(df_cls), n_target * pool_factor)
                candidates = df_cls.nlargest(n_pool, "marker_score")
                top_cells = candidates.sample(n=n_target, random_state=42).index
            else:
                top_cells = df_cls.sample(n=n_target, random_state=42).index
            sampled_idx.extend(top_cells)

    else:
        raise ValueError(f"Unknown sample_mode: {mode}")

    adata = adata[sampled_idx, :].copy()
    print(f"[INFO] ref: Shape after subsampling {adata.shape}")
    return adata


def plot_spatial_comparison(
    adata,
    true_label_col: str,
    pred_label_col: str,
    output_path: str,
    spot_size: int = 100,
    figsize: tuple = (18, 8),
    exclude_unassigned: bool = False,
    save_confusion: bool = True,
):
    """
    Plot spatial plots of true and/or predicted labels.
    - Use predefined colors for known subclasses.
    - Fallback to Scanpy default_102 palette for others.
    - If both true and predicted labels exist, plot side by side.
    - Optionally save a true-label-normalized confusion matrix.
    """

    predefined_palette = {
        # 蓝色系（L2, RELN, VIP 等）
        "L2": "#1f77b4",  # 深蓝
        "RELN": "#4292c6",  # 中蓝
        "VIP": "#6baed6",  # 浅蓝
        "VIP_RELN": "#9ecae1",  # 最浅蓝

        # 绿色系（L2/3, L3/4/5, SST, LAMP5 等）
        "L2/3": "#2ca02c",  # 深绿
        "L2/3/4": "#4caf50",  # 中绿
        "L3": "#388e3c",  # 新增：介于 L2/3 和 L3/4
        "L3/4/5": "#66bb6a",  # 中浅绿
        "SST": "#81c784",  # 浅绿
        "LAMP5": "#a5d6a7",  # 最浅绿
        "LAMP5-RELN": "#c8e6c9",  # 放在绿色系，比 LAMP5 (#a5d6a7) 更浅

        # 紫色系（L3/4, L4, PVALB, PV_CHC 等）
        "L3/4": "#9467bd",  # 深紫
        "L4": "purple",  # 中紫
        "PVALB": "#b39ddb",  # 浅紫
        "PV": "#b39ddb",  # 浅紫
        "PV_CHC": "#c0a5e0",  # 最浅紫
        "PV-CHC": "#c0a5e0",  # 最浅紫

        # 橙色系（L4/5, L4/5/6, ASC 等）
        "L4/5": "#ff7f0e",  # 深橙
        "L4/5/6": "#ffa726",  # 中橙
        "L5": "#ffb347",  # 新增：介于 L4/5 和 L5/6
        "L5/6": "#ffcc80",  # 浅橙

        # 红色系（L5/6, VLMC 等）
        "ASC": "#e31a1c",  # 深红
        "Ast": "#e31a1c",  # 深红
        "VLMC": "#ef5350",  # 浅红

        # 黄色系（L6, OLG 等）
        "L6": "#d4ac0d",  # 深黄
        "OLG": "#ffd54f",  # 浅黄

        # 灰色系（MG, OPC, EC 等）
        "MG": "#7f7f7f",  # 深灰
        "OPC": "#a0a0a0",  # 中灰
        "EC": "#f46d43",  # 珊瑚橙红
        "unassigned": "#d0d0d0",  # 浅灰
    }
    mapping = {
        "Astrocytes": "ASC",
        "L2 IT neurons": "L2",
        "L2/3 IT neurons": "L2/3",
        "L3 IT neurons": "L3",
        "L3-6 IT neurons": "L3/4/5",
        "L4 IT neurons": "L4",
        "L5 ET neurons": "L4/5",
        "L5/6 IT neurons": "L5/6",
        "L5/6 NP neurons": "L5/6",
        "L6 CT neurons": "L6",
        "L6 CAR3 neurons": "L6",
        "L6b neurons": "L6",
        "LAMP5 neurons": "LAMP5",
        "Microglia": "MG",
        "Oligodendrocytes": "OLG",
        "Oligodendrocyte precursor cells": "OPC",
        "PVALB neurons": "PVALB",
        "PVALB Chandelier neurons": "PV_CHC",
        "SST neurons": "SST",
        "SST CHODL neurons": "SST",
        "VIP neurons": "VIP",
        "RELN neurons": "RELN",
        "Vascular cells": "VLMC",
    }

    predefined_palette.update({
        k: predefined_palette[v] for k, v in mapping.items() if v in predefined_palette
    })

    def make_palette(categories, predefined):
        """Build palette: predefined first, then fallback to default_102."""
        import scanpy as sc
        base_colors = sc.pl.palettes.default_102
        palette = {}

        # Assign predefined colors
        for cat in categories:
            if cat in predefined:
                palette[cat] = predefined[cat]

        # Assign fallback colors
        unused_colors = [c for c in base_colors if c not in palette.values()]
        i = 0
        for cat in categories:
            if cat not in palette:
                palette[cat] = unused_colors[i % len(unused_colors)]
                i += 1

        # Report how many used fallback
        n_fallback = len([c for c in categories if c not in predefined])
        if n_fallback > 0:
            print(f"[INFO] {n_fallback} categories used fallback colors.")

        return palette

    # --- Make a working copy to avoid modifying the original ---
    adata = adata.copy()
    if "spatial" not in adata.obsm:
        for cols in [("spatial1", "spatial2"), ("x", "y"), ("X", "Y"), ("rx", "ry"), ("coor_x", "coor_y")]:
            if all(col in adata.obs.columns for col in cols):
                adata.obsm["spatial"] = adata.obs.loc[:, list(cols)].to_numpy(dtype=float)
                break
    elif "spatial" in adata.obsm:
        adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=float)

    if exclude_unassigned and "unassigned" in adata.obs[pred_label_col].cat.categories:
        before = adata.n_obs
        adata = adata[adata.obs[pred_label_col] != "unassigned"].copy()
        after = adata.n_obs
        print(f"[INFO] Excluded 'unassigned' cells ({before - after} removed, {after} remaining).")

    # --- Check available columns ---
    has_true = true_label_col in adata.obs.columns
    has_pred = pred_label_col in adata.obs.columns
    if not has_pred:
        print(f"[ERROR] Predicted label column '{pred_label_col}' not found. Skip plotting.")
        return

    # --- Collect categories ---
    true_cats = list(adata.obs[true_label_col].cat.categories) if has_true else []
    pred_cats = list(adata.obs[pred_label_col].cat.categories) if has_pred else []
    all_cats = sorted(set(true_cats) | set(pred_cats))

    # --- Build unified palette ---
    palette_map = make_palette(all_cats, predefined_palette)

    # --- Setup figure ---
    n_panels = 1 + int(has_true)
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    # --- Plot true labels ---
    if has_true:
        sc.pl.spatial(
            adata,
            color=true_label_col,
            spot_size=spot_size,
            palette=[palette_map[c] for c in adata.obs[true_label_col].cat.categories],
            ax=axes[0],
            show=False
        )
        axes[0].set_title(f'True Labels ({true_label_col})')

    # --- Plot predicted labels ---
    sc.pl.spatial(
        adata,
        color=pred_label_col,
        spot_size=spot_size,
        palette=[palette_map[c] for c in adata.obs[pred_label_col].cat.categories],
        ax=axes[-1],
        show=False
    )
    axes[-1].set_title(f'Predicted Labels ({pred_label_col})')

    # --- Add common title ---
    suffix = adata.uns.get("suffix", "")
    query_name = adata.uns.get("query_name", "")
    if suffix or query_name:
        fig.suptitle(f"Query: {query_name}\n{suffix}", fontsize=12, y=0.98)

    # --- Save figure ---
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[INFO] Saved spatial comparison to {output_path}")

    # --- Also plot confusion matrix if both labels exist ---
    if save_confusion and has_true and has_pred:
        cm_recall = pd.crosstab(
            adata.obs[true_label_col],
            adata.obs[pred_label_col],
            normalize="index"
        )
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_recall, annot=False, linewidths=0.2, cmap="viridis")
        plt.title(f"Confusion Matrix\n(True={true_label_col}, Pred={pred_label_col})")
        cm_path = output_path.replace("spatial.png", "confusion.png")
        plt.savefig(cm_path, bbox_inches="tight", dpi=300)
        plt.close()
        print(f"[INFO] Saved confusion matrix to {cm_path}")

def plot_label_proportion_comparison(
    pred_df: pd.DataFrame,
    output_path: str,
    true_col: str = "true_label",
    pred_col: str = "pred_label",
    title: str = "True vs Predicted Label Proportions",
    show_values: bool = True,
    value_fmt: str = "{:.1%}",
):
    """Plot true vs predicted label proportions as a grouped bar plot."""
    pred_df = pred_df.copy()

    if pred_col not in pred_df.columns:
        raise KeyError(f"{pred_col} not found in pred_df.")

    pred_df[pred_col] = pred_df[pred_col].astype(str)

    if true_col in pred_df.columns:
        pred_df[true_col] = pred_df[true_col].astype(str)

        true_props = pred_df[true_col].value_counts(normalize=True).sort_index()
        pred_props = pred_df[pred_col].value_counts(normalize=True).sort_index()

        props_df = pd.DataFrame({
            "True": true_props,
            "Predicted": pred_props,
        }).fillna(0)

        props_df["Pred_minus_True"] = props_df["Predicted"] - props_df["True"]
        props_df = props_df.sort_values("True", ascending=False)

        plot_cols = ["True", "Predicted"]
    else:
        pred_props = pred_df[pred_col].value_counts(normalize=True).sort_index()

        props_df = pd.DataFrame({
            "Predicted": pred_props,
        }).fillna(0)

        props_df = props_df.sort_values("Predicted", ascending=False)
        plot_cols = ["Predicted"]

    props_df.index.name = "label"

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.splitext(output_path)[0] + ".csv"
    props_df.to_csv(csv_path)

    ax = props_df[plot_cols].plot(
        kind="bar",
        figsize=(12, max(7, 0.35 * len(props_df))),
        width=0.75,
    )

    ax.set_title(title)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Label")
    plt.xticks(rotation=45, ha="right")

    # Add proportion values above each bar.
    if show_values:
        max_height = 0.0

        for container in ax.containers:
            for bar in container:
                height = bar.get_height()
                max_height = max(max_height, height)

                # Skip zero-height bars to reduce visual clutter.
                if height <= 0:
                    continue

                ax.annotate(
                    value_fmt.format(height),
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=90,
                )

        # Leave extra space for text labels.
        upper = max(0.05, max_height * 1.25)
        ax.set_ylim(0, min(1.05, upper))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved label proportion plot: {output_path}")
    print(f"[INFO] Saved label proportion table: {csv_path}")

    return csv_path


def dev_sum(df: pd.DataFrame):
    """
    Normalize a DataFrame by columns, dividing each value by the sum of its column.
    """
    v = df.values.copy()  # Use a copy to avoid modifying the original data
    col_sums = np.sum(v, axis=0)
    # Prevent division by zero
    v[:, col_sums > 0] /= col_sums[col_sums > 0]
    return pd.DataFrame(v, index=df.index, columns=df.columns)

def run_prediction_pipeline(
        adata: sc.AnnData,
        pretrained_model: pd.DataFrame,
        marker_gene_dict: dict,
        output_folder: str,
        true_label_col: str = 'SubClass',
        study_col: str = 'slice',
        layer_col: str = 'layer',
        pred_col_name: str = 'subclass_pre'
):
    """
    Run the full MetaNeighbor-based evaluation and visualization pipeline.

    Args:
        adata (sc.AnnData): Input AnnData object with gene expression and metadata.
        pretrained_model (pd.DataFrame): Pretrained MetaNeighbor reference model_raw.
        marker_gene_dict (dict): Marker gene dictionary for dotplot visualization.
        output_folder (str): Directory for saving outputs.
        true_label_col (str): Column name of true labels in adata.obs.
        study_col (str): Column name of study/sample in adata.obs.
        layer_col (str): Column name for spatial layer information in adata.obs.
        pred_col_name (str): Column name for predicted labels to be stored in adata.obs.
    """
    # --- 0. Preparation ---
    print(f"--- Pipeline started. Output will be saved to: {output_folder} ---")
    os.makedirs(output_folder, exist_ok=True)
    adata = adata.copy()

    # Ensure correct datatypes
    adata.obs[true_label_col] = adata.obs[true_label_col].astype("category")
    adata.obs[study_col] = adata.obs[study_col].astype("category")
    if layer_col in adata.obs:
        adata.obs[layer_col] = adata.obs[layer_col].astype("category")
    if "genenames" in adata.var.columns:
        adata.var_names = adata.var["genenames"].astype(str)
        adata.var_names_make_unique()
    elif "gene_symbol" in adata.var.columns:
        adata.var_names = adata.var["gene_symbol"].astype(str)
        adata.var_names_make_unique()

    # Remove duplicated gene symbols
    adata = adata[:, ~adata.var_names.duplicated()].copy()

    # --- 1. Run MetaNeighborUS ---
    print("--- 1. Running MetaNeighborUS to get predictions ---")
    import pymn
    pymn.MetaNeighborUS(
        adata,
        study_col=study_col,
        ct_col=pred_col_name,  # use predicted labels as input for AUROC calculation
        trained_model=pretrained_model,
        one_vs_best=True
    )

    auroc_results = adata.uns['MetaNeighborUS_1v1']
    print(f"Predictions stored in 'adata.obs[{pred_col_name}]'.")

    # AUROC heatmap
    pymn.plotMetaNeighborUS_pretrained(
        adata, cmap="coolwarm", mn_key='MetaNeighborUS_1v1',
        figsize=(10, 10), show=False
    )
    plt.savefig(os.path.join(output_folder, '0_MetaNeighborUS_AUROC_heatmap.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

    # --- 2. Evaluation & Visualization ---
    print("\n--- 2. Starting evaluation and visualization ---")

    # a. Marker gene dotplot
    print("Saving marker gene dotplot...")
    # check if all marker genes exist in adata.var_names
    all_genes = {g for genes in marker_gene_dict.values() for g in genes}
    missing = all_genes - set(adata.var_names)

    if missing:
        print(f"[WARN] {len(missing)} marker genes not found in adata, filtering...")
        marker_gene_dict = {
            ct: [g for g in genes if g in adata.var_names]
            for ct, genes in marker_gene_dict.items()
        }
        marker_gene_dict = {ct: genes for ct, genes in marker_gene_dict.items() if genes}

    sc.pl.dotplot(adata, marker_gene_dict, groupby=pred_col_name, use_raw=False, show=False)
    plt.savefig(os.path.join(output_folder, '1a_dotplot_predicted_labels.png'), bbox_inches='tight')
    plt.close()
    sc.pl.dotplot(adata, marker_gene_dict, groupby=true_label_col, use_raw=False, show=False)
    plt.savefig(os.path.join(output_folder, '1b_dotplot_true_labels.png'), bbox_inches='tight')
    plt.close()

    # b. Distribution across spatial layers
    if layer_col in adata.obs:
        print("Analyzing distribution in layers...")
        layer_dist = pd.crosstab(adata.obs[layer_col], adata.obs[pred_col_name])
        layer_dist_norm_row = layer_dist.div(layer_dist.sum(axis=1), axis=0)
        dfwide = dev_sum(layer_dist_norm_row)
        plt.figure(figsize=(12, 4))
        sns.heatmap(dfwide, annot=False, cmap="viridis", linewidths=0.1)
        plt.title('Distribution of Predicted Cell Types across Layers')
        plt.savefig(os.path.join(output_folder, '2_layer_distribution_heatmap.png'),
                    bbox_inches='tight')
        plt.close()

    # c. Cell type proportions
    print("Comparing cell type proportions...")
    true_props = adata.obs[true_label_col].value_counts(normalize=True).sort_index()
    pred_props = adata.obs[pred_col_name].value_counts(normalize=True).sort_index()
    props_df = pd.DataFrame({'True': true_props, 'Predicted': pred_props})
    props_df.plot(kind='bar', figsize=(12, 7), position=0.5, width=0.4)
    plt.title('Proportion of Cell Types: True vs. Predicted')
    plt.ylabel('Proportion')
    plt.xticks(rotation=45, ha='right')
    plt.savefig(os.path.join(output_folder, '3_proportion_comparison.png'), bbox_inches='tight')
    plt.close()

    # d. Confusion matrix
    print("Generating confusion matrices...")
    cm_recall = pd.crosstab(
        adata.obs[true_label_col], adata.obs[pred_col_name], normalize='index'
    )
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_recall, annot=True, fmt='.2f', cmap='viridis')

    plt.title('Confusion Matrix (Normalized by True Label -> Recall)')
    plt.savefig(os.path.join(output_folder, '4a_confusion_matrix_recall.png'), bbox_inches='tight')
    plt.close()

    # e. Spatial plots
    print("Generating spatial plots...")

    # --- Unified palette (align plot_spatial_comparison) ---
    predefined_palette = {
        "L2": "#1f77b4", "RELN": "#4292c6", "VIP": "#6baed6", "VIP_RELN": "#9ecae1",
        "L2/3": "#2ca02c", "L2/3/4": "#4caf50", "L3/4/5": "#66bb6a", "SST": "#81c784", "LAMP5": "#a5d6a7",
        "L3/4": "#9467bd", "L4": "purple", "PVALB": "#b39ddb", "PV_CHC": "#c0a5e0",
        "L4/5": "#ff7f0e", "L4/5/6": "#ffa726", "L5/6": "#ffcc80",
        "ASC": "#e31a1c", "VLMC": "#ef5350",
        "L6": "#d4ac0d", "OLG": "#ffd54f",
        "MG": "#7f7f7f", "OPC": "#a0a0a0", "EC": "#f46d43",
        "unassigned": "#d0d0d0",  # 浅灰
    }

    def make_palette(categories, predefined):
        import scanpy as sc
        base_colors = sc.pl.palettes.default_102
        palette = {}
        for cat in categories:
            if cat in predefined:
                palette[cat] = predefined[cat]
        unused_colors = [c for c in base_colors if c not in palette.values()]
        i = 0
        for cat in categories:
            if cat not in palette:
                palette[cat] = unused_colors[i % len(unused_colors)]
                i += 1
        return palette

    # unified palette for both true and predicted labels
    all_categories = sorted(set(adata.obs[true_label_col].dropna().unique()) |
                            set(adata.obs[pred_col_name].dropna().unique()))
    palette_map = make_palette(all_categories, predefined_palette)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    sc.pl.spatial(
        adata,
        color=true_label_col,
        spot_size=100,
        palette=[palette_map[c] for c in adata.obs[true_label_col].cat.categories],
        ax=axes[0],
        show=False
    )
    axes[0].set_title(f'True Labels ({true_label_col})')

    sc.pl.spatial(
        adata,
        color=pred_col_name,
        spot_size=100,
        palette=[palette_map[c] for c in adata.obs[pred_col_name].cat.categories],
        ax=axes[1],
        show=False
    )
    axes[1].set_title(f'Predicted Labels ({pred_col_name})')

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, '5_spatial_comparison.png'),
                bbox_inches='tight', dpi=300)
    plt.close()

    # f. Classification metrics
    print("Calculating classification metrics...")
    report = classification_report(adata.obs[true_label_col], adata.obs[pred_col_name], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(os.path.join(output_folder, '6a_classification_report.csv'))

    ari_score = adjusted_rand_score(adata.obs[true_label_col], adata.obs[pred_col_name])
    with open(os.path.join(output_folder, '6b_ari_score.txt'), 'w') as f:
        f.write(f"Adjusted Rand Index (ARI): {ari_score:.4f}\n")

    print(f"\n--- Pipeline finished successfully. All outputs are in {output_folder} ---")
    return adata


def _get_label_transfer_config(stage2_config):
    """Read opt-in flags without modifying the caller's config."""
    from copy import deepcopy

    config = deepcopy((stage2_config or {}).get("label_transfer") or {})
    flags = ("use_expr", "use_cls", "use_teacher", "use_homo")

    for name in flags:
        config.setdefault(name, False)
        if not isinstance(config[name], bool):
            raise TypeError(f"label_transfer.{name} must be a bool")

    if config["use_teacher"] and not config["use_cls"]:
        raise ValueError("use_teacher=True requires use_cls=True")

    return config

# Append these top-level definitions after the existing functions.
# Generated for the inspected local master; existing helpers are excluded.

def _transfer_expression_matrix(adata, homo_order, stats=None):
    """Normalize expression in a fixed HOMO order without changing adata."""
    from sklearn.preprocessing import normalize

    homo_order = [str(value) for value in homo_order]
    if not homo_order or len(set(homo_order)) != len(homo_order):
        raise ValueError("homo_order must be nonempty and unique")
    if adata.n_obs == 0:
        raise ValueError("Expression input has no cells")
    available = set(adata.var["homo_connect_id"].astype(str))
    missing = set(homo_order) - available
    if missing:
        raise ValueError(f"Missing {len(missing)} required HOMO groups")

    counts = sparse.csr_matrix(adata.X, copy=True)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Expression input must be finite and nonnegative")
    value = homo_profile_matrix_from_expression(adata, counts, homo_order)
    value = value.astype(np.float32)
    totals = np.asarray(value.sum(axis=1)).ravel()
    value = value.multiply((1e4 / np.maximum(totals, 1e-8))[:, None]).tocsr()
    value.data = np.log1p(value.data)

    if stats is None:
        means = np.asarray(value.mean(axis=0)).ravel()
        positive = means[means > 0]
        if not len(positive):
            raise ValueError("Expression input contains no positive counts")
        floor = max(0.01, float(np.quantile(positive, 0.1)))
        stats = {
            "homo_order": homo_order,
            "log_means": means.copy(),
            "floor": floor,
            "denominators": np.sqrt(np.maximum(means, floor)),
        }

    if list(stats["homo_order"]) != homo_order:
        raise ValueError("Normalization stats have a different HOMO order")
    denominators = np.asarray(stats["denominators"], dtype=np.float32)
    if (denominators.shape != (len(homo_order),)
            or not np.isfinite(denominators).all()
            or (denominators <= 0).any()):
        raise ValueError("Invalid normalization denominators")

    value = normalize(value.multiply(1.0 / denominators[None, :]).tocsr())
    if not np.isfinite(value.data).all():
        raise ValueError("Expression normalization produced nonfinite values")
    return value, stats


def _transfer_options(stage2_config):
    """Resolve task-local defaults without changing shared Stage2 defaults."""
    options = {
        "expr_dim": 128, "expr_weight": 0.5,
        "source_ce_weight": 0.5, "query_recon_weight": 0.3,
        "teacher_weight": 0.1, "teacher_neighbors": 50,
        "teacher_smoothing": 0.05, "cosine_scale": 5.0,
        "label_smoothing": 0.05, "recon_scope": "joint",
        "relative_pe": 0.01, "epochs": 200, "lr": 5e-4,
        "weight_decay": 1e-8, "context_size": 1000,
    }
    options.update(_get_label_transfer_config(stage2_config))
    if "spatial" in options:
        options["spatial"] = _transfer_spatial_options(options["spatial"])
        options["relative_pe"] = (options["spatial"]["pe_weight"]
                                  if options["spatial"]["use_pe"] else 0.0)
    if options["recon_scope"] not in {"joint", "ref", "none"}:
        raise ValueError("recon_scope must be joint, ref, or none")
    for key in ("expr_weight", "label_smoothing", "teacher_smoothing"):
        if not 0 <= options[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    for key in ("source_ce_weight", "query_recon_weight", "teacher_weight", "relative_pe"):
        if options[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("expr_dim", "teacher_neighbors", "epochs", "context_size"):
        if not isinstance(options[key], int) or options[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if options["lr"] <= 0 or options["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    return options


def _transfer_dictionary(gene_dict):
    """Read the canonical vocabulary; native gene IDs must match its index."""
    if isinstance(gene_dict, pd.DataFrame):
        table = gene_dict.copy()
    elif hasattr(gene_dict, "var"):
        table = gene_dict.var.copy()
    else:
        table = sc.read_h5ad(str(gene_dict)).var.copy()
    table.index = table.index.astype(str)
    if not table.index.is_unique:
        raise ValueError("Gene vocabulary contains duplicate IDs")
    if "homo_connect_id" not in table:
        raise KeyError("Gene vocabulary is missing homo_connect_id")
    return table


def _prepare_transfer_inputs(reference, queries, label_key, gene_dict,
                             max_cells_per_label=100, n_hvg=5000,
                             min_genes=1, min_cells=1, counts_layer=None,
                             seed=42, prepared=False):
    """Prepare native counts using source-only HVGs and a common HOMO panel.

    prepared=True preserves existing sampled cells, genes and BB embeddings.
    This mode is for explicitly prepared/cached inputs, not arbitrary embeddings.
    Query annotations are never used for sampling, feature selection or fitting.
    """
    import anndata as ad

    if not isinstance(queries, dict) or not queries:
        raise ValueError("queries must be a nonempty dict of named AnnData objects")
    if any(not isinstance(k, str) or not k or k == "reference" for k in queries):
        raise ValueError("Query names must be nonempty strings other than reference")
    if label_key is None or label_key not in reference.obs:
        raise KeyError("A reference label column is required")
    dictionary = _transfer_dictionary(gene_dict)
    domains = {"reference": reference, **queries}
    result, audit = {}, {}
    for name, original in domains.items():
        if not original.obs_names.is_unique or not original.var_names.is_unique:
            raise ValueError(f"{name}: cell and gene IDs must be unique")
        data = original.copy()
        if name == "reference" and data.obs[label_key].isna().any():
            raise ValueError("Reference labels contain missing values")
        if not prepared and name == "reference":
            data, _ = sample_cells_by_label(data, label_key, max_cells_per_label, seed)
        source_x = data.X if counts_layer is None else data.layers[counts_layer]
        counts = sparse.csr_matrix(source_x, copy=True)
        if not np.isfinite(counts.data).all() or (counts.data < 0).any():
            raise ValueError(f"{name}: counts must be finite and nonnegative")
        if not np.equal(counts.data, np.floor(counts.data)).all():
            raise ValueError(f"{name}: supply raw integer counts, not log-normalized data")
        data.X = counts
        if not prepared:
            keep = np.asarray((counts > 0).sum(axis=1)).ravel() >= min_genes
            data = data[keep].copy()
        if not data.n_obs:
            raise ValueError(f"{name}: no cells remain")
        keep = data.var_names.astype(str).isin(dictionary.index)
        if not keep.any():
            raise ValueError(f"{name}: gene IDs do not match the canonical vocabulary")
        if prepared and not keep.all():
            raise ValueError(f"{name}: prepared inputs include unknown vocabulary genes")
        data = data[:, keep].copy()
        data.var = dictionary.loc[data.var_names.astype(str)].copy()
        groups = data.var["homo_connect_id"].astype(str)
        eligible = groups.map(valid_homo_value).to_numpy(bool)
        eligible &= ~groups.str.lower().isin({"na", ""}).to_numpy()
        if "mean_stereo" in data.var:
            means = pd.to_numeric(data.var["mean_stereo"], errors="coerce").to_numpy()
            eligible &= np.isfinite(means) & (means > 0)
        if prepared and not eligible.all():
            raise ValueError(f"{name}: prepared genes include invalid HOMO/corpus-mean entries")
        data = data[:, eligible].copy()
        labels = data.obs[label_key].astype(str).to_numpy().copy() if name == "reference" else None
        coordinates = None
        if "spatial" in data.obsm:
            coordinates = np.asarray(data.obsm["spatial"], dtype=np.float32).copy()
            if coordinates.ndim != 2 or coordinates.shape[1] < 2 or not np.isfinite(coordinates[:, :2]).all():
                raise ValueError(f"{name}: spatial coordinates must have two finite columns")
            coordinates = coordinates[:, :2]
        data.obs = pd.DataFrame(index=data.obs_names.copy())
        if labels is not None:
            data.obs[label_key] = labels
        if coordinates is not None:
            data.obsm["spatial"] = coordinates
        if not prepared:
            data.obsm.pop("bb_emb", None)
            data.obsm.pop("rna_emb", None)
        result[name] = data
        audit[name] = {"input_cells": original.n_obs, "retained_cells": data.n_obs}

    common = set.intersection(*(set(d.var.homo_connect_id.astype(str)) for d in result.values()))
    if not common:
        raise ValueError("No common measured HOMO groups across reference and queries")
    if prepared:
        if any(set(d.var.homo_connect_id.astype(str)) != common for d in result.values()):
            raise ValueError("Prepared inputs must already share exactly the same HOMO panel")
        selected = result["reference"].var_names.astype(str).tolist()
    else:
        source = result["reference"]
        keep = source.var.homo_connect_id.astype(str).isin(common).to_numpy()
        keep &= np.asarray((source.X > 0).sum(axis=0)).ravel() >= min_cells
        candidate = source[:, keep].copy()
        x = candidate.X.astype(np.float32).tocsr(copy=True)
        x = x.multiply((1e4 / np.maximum(np.asarray(x.sum(1)).ravel(), 1e-8))[:, None]).tocsr()
        detection = np.asarray((x > 0).mean(axis=0)).ravel()
        x.data = np.log1p(x.data)
        ranking = ad.AnnData(X=x, var=pd.DataFrame(index=candidate.var_names.copy()))
        sc.pp.highly_variable_genes(ranking, n_top_genes=min(n_hvg, candidate.n_vars), flavor="seurat")
        ranks = ranking.var.copy()
        ranks = ranks.loc[detection >= 0.01].sort_values("dispersions_norm", ascending=False, kind="stable")
        if len(ranks) < n_hvg:
            raise ValueError(f"Only {len(ranks)} eligible source genes; reduce n_hvg explicitly")
        selected = ranks.index[:n_hvg].astype(str).tolist()
    selected_groups = sorted(set(result["reference"].var.loc[selected, "homo_connect_id"].astype(str)))
    for name, data in result.items():
        keep = data.var_names.isin(selected) if name == "reference" else data.var.homo_connect_id.astype(str).isin(selected_groups).to_numpy()
        result[name] = data[:, keep].copy()
        if set(result[name].var.homo_connect_id.astype(str)) != set(selected_groups):
            raise ValueError(f"{name}: selected HOMO coverage is incomplete")
    return result, {"groups": selected_groups, "source_genes": result["reference"].var_names.astype(str).tolist(),
                    "cohorts": audit, "prepared": prepared, "query_labels_used": False}


def _fit_transfer_expression(domains, groups, dimension=128, seed=42):
    """Fit SVD on reference only; use each full cohort's normalization stats."""
    from sklearn.decomposition import TruncatedSVD

    if min(domains["reference"].n_obs, len(groups)) < dimension:
        raise ValueError("expr_dim exceeds the reference cell or HOMO-group count")
    projector, statistics = None, {}
    for name in ["reference"] + [n for n in domains if n != "reference"]:
        matrix, statistics[name] = _transfer_expression_matrix(domains[name], groups)
        if name == "reference":
            projector = TruncatedSVD(n_components=dimension, n_iter=7, random_state=seed).fit(matrix)
        values = projector.transform(matrix).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: expression embedding contains nonfinite values")
        domains[name].obsm["rna_emb"] = values
    return projector, statistics


def _build_transfer_teacher(reference_rna, labels, query_rna, neighbors=50, smoothing=0.05):
    """Build a frozen source-label KNN teacher without query truth."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import normalize

    if len(reference_rna) < neighbors:
        raise ValueError("The reference has fewer cells than teacher_neighbors")
    teacher = KNeighborsClassifier(n_neighbors=neighbors, weights="distance", metric="cosine",
                                  algorithm="brute", n_jobs=2)
    teacher.fit(normalize(reference_rna), np.asarray(labels, dtype=str))
    targets = {}
    for name, values in query_rna.items():
        p = teacher.predict_proba(normalize(values)).astype(np.float32)
        p /= p.sum(axis=1, keepdims=True)
        targets[name] = {"probabilities": (1 - smoothing) * p + smoothing / len(teacher.classes_),
                         "weights": p.max(axis=1) ** 2}
    return teacher.classes_.astype(str), targets


def _transfer_stage1_config(stage1_config=None):
    """Return a task-local frozen mixed-L0 preset; never mutate global presets."""
    from copy import deepcopy
    from brainbeacon.configs.stage1_config import stage1_config as defaults

    config = deepcopy(defaults)
    config.update(use_hvg=False, emb_layer=0, batch_size=16, num_workers=0, strict_load=False,
                  use_gene_id_emb=False, use_homo_emb=True, use_esm_emb=True,
                  use_rna_type_emb=True, use_pos_emb=False,
                  use_gene_deviation=False, use_cell_density=False,
                  use_mean_norm=True, comp_center=["esm"],
                  comp_scale={"esm": 0.1, "pos": 0.1, "rna": 0.1})
    if stage1_config:
        config.update(deepcopy(stage1_config))
    if config.get("use_hvg"):
        raise ValueError("The transfer panel is already selected; Stage1 use_hvg must be False")
    return config


def _transfer_coordinates(data):
    """Return normalized spatial coordinates, or native missing coordinates."""
    if "spatial" not in data.obsm:
        return np.full((data.n_obs, 2), -1.0, dtype=np.float32)
    xy = np.asarray(data.obsm["spatial"], dtype=np.float32)[:, :2].copy()
    if not np.isfinite(xy).all():
        raise ValueError("Spatial coordinates contain nonfinite values")
    return ((xy - xy.min(axis=0)) / (np.ptp(xy, axis=0) + 1e-8)).astype(np.float32)


def _load_transfer_backbone(stage2_config, gene_dict, checkpoint, bb_dimension):
    """Construct the current native Stage2 and load every native parameter."""
    from copy import deepcopy
    import torch
    from brainbeacon.configs.stage2_config import stage2_config as defaults
    from brainbeacon.bbcellformer.model.cellformer import OmicsFormer

    table = _transfer_dictionary(gene_dict)
    config = deepcopy(defaults)
    config.update(deepcopy(stage2_config or {}))
    config.pop("label_transfer", None)
    if (config.get("mask_type", "hidden") != "hidden" or config.get("head_type") is not None
            or config.get("latent_mod", "vae") != "vae"):
        raise ValueError("Transfer extensions require the native hidden-mask decoder model")
    if config.get("dsbn") or config.get("dar") or config.get("ecs") or config.get("input_covariate"):
        raise ValueError("This transfer adapter requires LN and no auxiliary covariate/adversarial objectives")
    config.update(gene_list=table.index.tolist(), out_dim=len(table),
                  bb_emb_dim=bb_dimension, gene_emb=None)
    native = OmicsFormer(**config)
    if checkpoint is not None:
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        wanted = native.state_dict()
        missing = [k for k, v in wanted.items() if k not in state or state[k].shape != v.shape]
        if missing:
            raise ValueError(f"Native Stage2 checkpoint is incomplete: {missing[:8]}")
        native.load_state_dict({k: state[k] for k in wanted}, strict=True)
    config.pop("gene_emb", None)
    return native, config


def _build_transfer_model(native, options, class_names):
    """Wrap current Stage2 modules locally; never patch global model methods."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from brainbeacon.bbcellformer.utils.data import XDict

    if not any(options[name] for name in ("use_expr", "use_cls", "use_teacher", "use_homo")):
        return native
    if native.embedder.inject_covariate or native.pre_latent_norm.type != "ln":
        raise ValueError("Unexpected native Stage2 covariate or normalization configuration")

    class TransferStage2(nn.Module):
        def __init__(self):
            super().__init__()
            self.native = native
            self.options = dict(options)
            hidden = native.bb_norm.normalized_shape[0]
            latent = native.latent.get_layer("vae").hid_2mu.out_features
            if options["use_expr"]:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(42)
                    self.expr_projection = nn.Linear(options["expr_dim"], hidden, bias=False)
                    nn.init.orthogonal_(self.expr_projection.weight)
            if options["use_cls"]:
                self.source_label_head = nn.Linear(latent, len(class_names))
                self.source_label_head.bias.requires_grad_(False)
            if native.use_hidden_pe:
                for p in native.embedder.pe_enc.parameters():
                    p.requires_grad_(False)

        def forward(self, item, encode_only=False):
            work = XDict(dict(item))
            h = self.native.linear_bb(work["bb_emb"])
            if self.options["use_expr"]:
                rna = work.get("rna_emb")
                if rna is None or rna.shape != (len(h), self.options["expr_dim"]):
                    raise ValueError("Aligned expression embeddings are required")
                projected = self.expr_projection(F.normalize(rna.to(h.dtype), dim=1))
                weight = self.options["expr_weight"]
                h = (1 - weight) * F.normalize(h, dim=1) + weight * F.normalize(projected, dim=1)
            if self.native.use_hidden_pe:
                xy = work["coord"]
                raw = self.native.embedder.pe_enc(xy)
                valid = (xy[:, 0] >= 0) & (xy[:, 1] >= 0)
                ratio = (h.detach().norm(dim=1, keepdim=True)
                         / raw.detach().norm(dim=1, keepdim=True).clamp_min(1e-8))
                pe = torch.where(valid[:, None], raw * ratio, torch.zeros_like(raw))
                h = h + self.options["relative_pe"] * pe
            work["h"] = self.native.bb_norm(h)
            if not encode_only:
                work = self.native.mask_model.apply_mask(work)
            work["h"] = self.native.encoder(work)["hidden"]
            work["h"] = self.native.pre_latent_norm(work)
            work["h"], kl = self.native.latent(work)
            output = {"latent": work["h"], "raw_kl": kl, "item": work}
            if not encode_only:
                output.update(self.native.decoder(work))
            if self.options["use_cls"]:
                output["logits"] = self.options["cosine_scale"] * F.linear(
                    F.normalize(work["h"], dim=1), F.normalize(self.source_label_head.weight, dim=1))
            return output

    return TransferStage2()


def _build_transfer_dataset(domains, labels, class_names, query_fit_rows=None,
                            query_fit_cells=2000, seed=42, training_names=None):
    """Build one aligned native-count bag per domain, with no query labels."""
    import torch
    from torch.utils.data import Dataset
    from brainbeacon.bbcellformer.utils.data import sparse_scipy_to_tensor

    class_index = {str(v): i for i, v in enumerate(class_names)}
    rng = np.random.default_rng(seed)
    entries, selections = {}, {}
    for name, data in domains.items():
        if name == "reference":
            rows = np.arange(data.n_obs)
        elif query_fit_rows is not None and name in query_fit_rows:
            rows = np.asarray(query_fit_rows[name], dtype=np.int64)
        else:
            size = data.n_obs if query_fit_cells is None else min(query_fit_cells, data.n_obs)
            rows = np.sort(rng.choice(data.n_obs, size=size, replace=False))
        if rows.ndim != 1 or not len(rows) or len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= data.n_obs:
            raise ValueError(f"{name}: invalid or duplicate fitting rows")
        selections[name] = rows.copy()
        codes = np.array([class_index[str(v)] for v in labels], dtype=np.int64)[rows] if name == "reference" else np.full(len(rows), -1, dtype=np.int64)
        entry = {
            "coord": torch.from_numpy(_transfer_coordinates(data)[rows].copy()),
            "x_seq": sparse_scipy_to_tensor(sparse.csr_matrix(data.X[rows])),
            "bb_emb": torch.from_numpy(np.asarray(data.obsm["bb_emb"][rows], dtype=np.float32).copy()),
            "label": torch.from_numpy(np.column_stack([codes, rows])),
            "gene_list": data.var_names.astype(str).tolist(),
            "homo_ids": data.var.homo_connect_id.astype(str).tolist(),
            "domain": name,
        }
        if "rna_emb" in data.obsm:
            entry["rna_emb"] = torch.from_numpy(np.asarray(data.obsm["rna_emb"][rows], dtype=np.float32).copy())
        entries[name] = entry
    # Match native monitoring splits; these rows are not an independent holdout.
    validation = {}
    for name, entry in entries.items():
        validation[name] = np.sort(np.random.choice(len(entry["label"]), max(1, int(len(entry["label"]) * 0.1)), replace=False))
    names = sorted(training_names if training_names is not None else entries)

    class TransferDataset(Dataset):
        def __len__(self):
            return len(names)
        def __getitem__(self, index):
            return dict(entries[names[index]])

    dataset = TransferDataset()
    dataset.entries, dataset.validation_rows, dataset.fit_rows = entries, validation, selections
    return dataset


def _transfer_batch(item, device, rows=None):
    """Slice only cell-aligned tensors and preserve gene/domain metadata."""
    import torch

    result = dict(item)
    if rows is not None:
        idx = torch.as_tensor(rows, dtype=torch.long)
        result["x_seq"] = result["x_seq"].index_select(0, idx).coalesce()
        for key in ("coord", "bb_emb", "label", "rna_emb"):
            if key in result:
                result[key] = result[key].index_select(0, idx)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in result.items()}


def _compute_transfer_loss(model, output, teacher_targets, n_queries, kl_divisors=None):
    """Combine native/HOMO NB+KL as one block with source CE/query soft CE."""
    import torch
    from torch.nn import functional as F

    options, item = model.options, output["item"]
    source = item["domain"] == "reference"
    zero = output["latent"].sum() * 0
    generative, ce, teacher = zero, zero, zero
    reconstruct = options["recon_scope"] == "joint" or (source and options["recon_scope"] == "ref")
    if reconstruct:
        idx = torch.tensor([model.native.embedder.feat_enc.gene_index[g] for g in item["gene_list"]], device=output["mean"].device)
        truth = item["x_seq"].to_dense()
        mean, theta = output["mean"][:, idx], output["disp"][:, idx]
        masked = item["input_mask"].sum(dim=1) > 0
        if not masked.any():
            raise ValueError("No cells selected for reconstruction")
        truth, mean, theta = truth[masked], mean[masked], theta[masked]
        mean = mean * (truth.sum(1, keepdim=True) / mean.sum(1, keepdim=True).clamp_min(1e-10))
        native_gene_n = truth.shape[1]
        if options["use_homo"]:
            groups = list(dict.fromkeys(item["homo_ids"]))
            positions = {g: [] for g in groups}
            for column, g in enumerate(item["homo_ids"]):
                positions[g].append(column)
            first = [positions[g][0] for g in groups]
            grouped_t, grouped_m, grouped_d = truth[:, first], mean[:, first], theta[:, first]
            for column, group in enumerate(groups):
                columns = positions[group]
                if len(columns) > 1:
                    total = mean[:, columns].sum(1)
                    extra = (mean[:, columns].square() / theta[:, columns].clamp_min(1e-10)).sum(1)
                    grouped_t[:, column] = truth[:, columns].sum(1)
                    grouped_m[:, column] = total
                    grouped_d[:, column] = total.square() / extra.clamp_min(torch.finfo(mean.dtype).tiny)
            truth, mean, theta = grouped_t, grouped_m, grouped_d
        eps = 1e-10
        nb = (torch.lgamma(theta + eps) + torch.lgamma(truth + 1) - torch.lgamma(truth + theta + eps)
              + (theta + truth) * torch.log(1 + mean / (theta + eps))
              + truth * (torch.log(theta + eps) - torch.log(mean + eps))).mean()
        divisor = native_gene_n if kl_divisors is None else kl_divisors[item["domain"]]
        if divisor <= 0:
            raise ValueError("KL divisors must be positive")
        # Preserve the recorded native loss's floating-point operation order.
        scaled_kl = output["raw_kl"] * (native_gene_n / divisor)
        generative = (scaled_kl + nb * native_gene_n) / native_gene_n
    if source and options["use_cls"]:
        ce = F.cross_entropy(output["logits"], item["label"][:, 0].long(), label_smoothing=options["label_smoothing"])
    if not source and options["use_teacher"]:
        stored = teacher_targets[item["domain"]]
        rows = item["label"][:, 1].long()
        targets = torch.as_tensor(stored["probabilities"], device=rows.device).index_select(0, rows)
        weights = torch.as_tensor(stored["weights"], device=rows.device).index_select(0, rows)
        teacher = (weights * -(targets * F.log_softmax(output["logits"], dim=1)).sum(1)).sum() / weights.sum().clamp_min(1e-12)
    total = generative + options["source_ce_weight"] * ce if source else (
        (options["query_recon_weight"] / max(n_queries, 1)) * generative
        + (options["teacher_weight"] / max(n_queries, 1)) * teacher)
    if not torch.isfinite(total):
        raise FloatingPointError(f"Nonfinite transfer loss in {item['domain']}")
    return total, {"generative": float(generative.detach()), "source_CE": float(ce.detach()), "teacher": float(teacher.detach())}


def _transfer_spatial_options(settings=None):
    """Validate opt-in spatial controls; existing callers retain their behavior."""
    from numbers import Real

    defaults = {
        "use_smooth": False, "smooth_k": 25, "smooth_alpha": 0.5,
        "use_rank": False, "rank_weight": 0.1,
        "use_dev": False, "dev_weight": 0.01,
        "use_density": False, "density_weight": 0.02,
        "use_pe": True, "pe_weight": 0.01,
    }
    if settings is None:
        return defaults
    if not isinstance(settings, dict):
        raise TypeError("label_transfer.spatial must be a dict")
    unknown = set(settings) - set(defaults)
    if unknown:
        raise ValueError("Unknown spatial options: " + ", ".join(sorted(unknown)))
    result = dict(defaults, **settings)
    for key in ("use_smooth", "use_rank", "use_dev", "use_density", "use_pe"):
        if not isinstance(result[key], bool):
            raise TypeError(key + " must be a bool")
    if isinstance(result["smooth_k"], bool) or not isinstance(result["smooth_k"], int) or result["smooth_k"] < 1:
        raise ValueError("smooth_k must be a positive integer")
    for key in ("smooth_alpha", "rank_weight", "dev_weight", "density_weight", "pe_weight"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(key + " must be finite and nonnegative")
    if result["smooth_alpha"] > 1:
        raise ValueError("smooth_alpha must be in [0, 1]")
    return result


def _transfer_spatial_stage1_config(config, settings):
    """Keep spatial settings in the saved task-local Stage1 configuration."""
    from copy import deepcopy

    result = deepcopy(config)
    settings = _transfer_spatial_options(settings)
    result.update(use_pos_emb=settings["use_rank"],
                  use_gene_deviation=settings["use_dev"],
                  use_cell_density=settings["use_density"],
                  cd_weight=settings["density_weight"], transfer_spatial=settings)
    result["comp_scale"] = dict(result.get("comp_scale") or {},
                                pos=settings["rank_weight"], dev=settings["dev_weight"])
    return result


def _transfer_stage1_view(data, config, assay):
    """Smooth only a private Stage1 input; leave RNA, NB and metrics untouched."""
    from brainbeacon.tokenizer import normalize_assay_name

    config = dict(config)
    if "transfer_spatial" not in config:
        return data, config
    settings = _transfer_spatial_options(config["transfer_spatial"])
    if normalize_assay_name(assay) == "snrna":
        config.update(use_gene_deviation=False, use_cell_density=False)
        return data, config
    smooth = settings["use_smooth"] and settings["smooth_alpha"] > 0
    if smooth or settings["use_dev"] or settings["use_density"]:
        if "spatial" not in data.obsm:
            raise ValueError("ST smooth/dev/density require obsm['spatial']")
        xy = np.asarray(data.obsm["spatial"], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy[:, :2]).all():
            raise ValueError("ST spatial coordinates must have two finite columns")
    if not smooth or data.n_obs < 2:
        return data, config
    view = data.copy()
    view.obsm["spatial"] = xy[:, :2].copy()
    k = min(settings["smooth_k"], data.n_obs - 1)
    distances = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(xy[:, :2]).kneighbors(xy[:, :2])[0][:, 1:]
    sigma = float(np.median(distances))
    if sigma <= 0:
        positive = distances[distances > 0]
        sigma = float(np.median(positive)) if positive.size else 1.0
    smoothed = manual_spatial_smooth(view, n_neighbors=k, inplace=False,
                                     sigma_mode="fixed", fixed_sigma=sigma)
    alpha = settings["smooth_alpha"]
    view.X = sparse.csr_matrix((1 - alpha) * view.X + alpha * smoothed, dtype=np.float32)
    if not np.isfinite(view.X.data).all() or (view.X.data < 0).any():
        raise FloatingPointError("Spatial smoothing produced invalid expression")
    return view, config


def _encode_transfer_stage1(data, gene_dict_path, checkpoint, config, species, assay, device):
    """Reuse native Stage1 primitives with secondary cell/gene QC disabled."""
    import torch
    from torch.utils.data import DataLoader
    from brainbeacon.pipeline import cell_embedding as native

    data, config = _transfer_stage1_view(data, config, assay)
    config = dict(config, gene_dict_path=str(gene_dict_path))
    tokens = native.tokenize_adata_in_memory(
        data.copy(), str(gene_dict_path), species=species, assay=assay,
        use_hvg=False, n_hvg=config.get("n_hvg", 5000), min_genes=0, min_cells=0,
        use_dev_abs=config.get("use_dev_abs", True),
        cell_density=config.get("use_cell_density", False),
        gene_niche=config.get("use_gene_deviation", False),
        use_mean_norm=config.get("use_mean_norm", True),
        hvg_log1p=config.get("hvg_log1p", False), radius_map=config.get("radius_map", "pretrain"))
    if not np.array_equal(np.asarray(tokens["cell_raw_index"]).astype(str), data.obs_names.astype(str)):
        raise ValueError("Stage1 tokenization changed the selected cells or their order")
    dataset = native.InMemoryTokenDataset(tokens, max_len=config["context_length"])
    loader = DataLoader(dataset, batch_size=config.get("batch_size", 16), shuffle=False,
                        num_workers=config.get("num_workers", 0), pin_memory=True)
    pipeline = native.CellEmbeddingPipeline(str(checkpoint), config, device=device)
    pipeline.model.eval()
    esm = torch.load(native.resolve_path("ESM_EMBED_PATH"), map_location="cpu", weights_only=False).to(device)
    esm = pipeline.apply_homo_mean_to_esm_map(esm)
    skip = config.get("pool_skip_tokens", 2)
    density = config.get("cd_weight", 0.02) if config.get("use_cell_density", False) else 0.0
    values, identities = [], []
    with torch.inference_mode():
        for indices, attention, homo, rna, ids, neighbor, expression in loader:
            indices, attention, homo, rna = (v.to(device) for v in (indices, attention, homo, rna))
            neighbor, expression = neighbor.to(device).long(), expression.to(device)
            projected_esm = esm.index_select(0, indices.reshape(-1).long()).reshape(len(indices), indices.shape[1], -1)
            mask = (~attention).long()
            output = pipeline.model(indices, homo, rna, attention, projected_esm, neighbor, mask)
            weights = None
            if config.get("weight_mode", "expression") == "expression":
                gene_expression = expression[:, 3:]
                if config.get("expr_mode") == "log1pnorm":
                    gene_expression = torch.log1p(gene_expression) / torch.log(torch.tensor(2.0, device=device))
                gene_expression = gene_expression / gene_expression.sum(1, keepdim=True).clamp_min(1e-6)
                weights = torch.cat([torch.zeros((len(indices), 2), device=device),
                    torch.full((len(indices), 1), density, device=device), gene_expression], dim=1)[:, skip:]
            pooled = native.masked_weighted_pooling(output[:, skip:], mask[:, skip:], expr_weights=weights,
                weight_mode=config.get("weight_mode", "expression"),
                weight_decay=config.get("weight_decay", 0.998), temperature=config.get("temperature", 300))
            values.append(pooled.cpu().numpy())
            identities.extend(ids)
    if not np.array_equal(np.asarray(identities).astype(str), data.obs_names.astype(str)):
        raise ValueError("Stage1 inference changed cell order")
    return np.concatenate(values).astype(np.float32)


def _transfer_stage1_embeddings(domains, gene_dict_path, stage1_checkpoint,
                                 stage1_config, species_by_name, assay_by_name, device,
                                 reuse_prepared=False, preserve_panel=True):
    """Call the existing frozen Stage1; accept caches only in explicit prepared mode."""
    from brainbeacon.pipeline.cell_embedding import run_stage1_pipeline

    for name, data in domains.items():
        if reuse_prepared and "bb_emb" in data.obsm:
            bb = np.asarray(data.obsm["bb_emb"])
            if bb.ndim != 2 or len(bb) != data.n_obs or not np.isfinite(bb).all():
                raise ValueError(f"{name}: invalid prepared BB embedding")
            continue
        if name not in species_by_name or name not in assay_by_name:
            raise ValueError(f"{name}: supply species_by_name and assay_by_name for Stage1")
        config = dict(stage1_config, gene_dict_path=str(gene_dict_path))
        if preserve_panel:
            data.obsm["bb_emb"] = _encode_transfer_stage1(data, gene_dict_path, stage1_checkpoint,
                config, species_by_name[name], assay_by_name[name], device)
            continue
        result = run_stage1_pipeline(
            data.copy(), str(gene_dict_path), str(stage1_checkpoint), config,
            species_by_name[name], assay_by_name[name], stage1_mode="memory", device=device)
        if not result.obs_names.equals(data.obs_names):
            raise ValueError(f"{name}: Stage1 changed cell order")
        data.obsm["bb_emb"] = np.asarray(result.obsm["bb_emb"], dtype=np.float32)


def _transfer_restore_initial_state(model, initial_state):
    """Optional development control: map a recorded native/fusion initialization."""
    import torch

    state = torch.load(str(initial_state), map_location="cpu", weights_only=False) if isinstance(initial_state, (str, os.PathLike)) else initial_state
    state = state.get("model_state_dict", state)
    if set(state) == set(model.state_dict()):
        model.load_state_dict(state, strict=True)
        return
    converted = {}
    for key in model.state_dict():
        original = key[len("native."):] if key.startswith("native.") else key
        if key == "expr_projection.weight":
            original = "rna_input_residual.projection.weight"
        if original not in state or state[original].shape != model.state_dict()[key].shape:
            raise ValueError(f"Initialization cannot provide {key}")
        converted[key] = state[original]
    model.load_state_dict(converted, strict=True)


def _fit_transfer_legacy(reference, queries, stage2_config, gene_dict_path,
                         stage1_checkpoint, stage2_checkpoint, output_dir,
                         stage1_config, species_by_name, assay_by_name, device, label_key=None):
    """Explicit all-off route through the current original pipeline."""
    import anndata as ad
    from copy import deepcopy
    from pathlib import Path
    from brainbeacon.configs.stage1_config import stage1_config as first_defaults
    from brainbeacon.configs.stage2_config import stage2_config as second_defaults
    from brainbeacon.pipeline.cell_embedding import run_stage2_pipeline

    if output_dir is None:
        raise ValueError("Provide output_dir for the original-pipeline route")
    config = deepcopy(second_defaults)
    config.update(deepcopy(stage2_config or {}))
    first = deepcopy(first_defaults)
    first.update(deepcopy(stage1_config or {}))
    scope = _transfer_options(config)["recon_scope"]
    config.setdefault("bb_emb_dim", first["dim_model"])
    domains = {"reference": reference.copy()}
    if scope == "joint":
        domains.update({n: d.copy() for n, d in queries.items()})
    _transfer_stage1_embeddings(domains, gene_dict_path, stage1_checkpoint, first,
                                species_by_name, assay_by_name, device, reuse_prepared=True, preserve_panel=False)
    data = ad.concat(list(domains.values()), keys=list(domains), label="slice", join="outer", merge="first", fill_value=0)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "transfer_model.pt"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    result = run_stage2_pipeline(data, stage1_checkpoint, stage2_checkpoint, config=config,
        do_fit=(scope != "none"), fit_epochs=config.get("epochs", 200), save_model_path=str(checkpoint), device=device)
    return {"format": "brainbeacon-label-transfer-v1", "legacy": True,
            "model": None, "native_checkpoint": str(checkpoint), "native_config": config,
            "stage1_config": first, "stage1_checkpoint": str(stage1_checkpoint),
            "gene_dict_path": str(gene_dict_path), "options": _transfer_options(config),
            "class_names": np.unique(reference.obs[label_key].astype(str)) if label_key in reference.obs else [],
            "reference_labels": reference.obs[label_key].astype(str).to_numpy().copy() if label_key in reference.obs else None,
            "reference_z": np.asarray(result.obsm["X_emb"])[result.obs["slice"].astype(str).eq("reference").to_numpy()].copy(),
            "panel": None, "projector": None, "normalization_stats": {},
            "species_by_name": dict(species_by_name), "assay_by_name": dict(assay_by_name),
            "spatial_by_name": {}, "fit_rows": {}, "history": [], "legacy_result": result}


def fit_label_transfer(reference, queries, label_key, gene_dict_path,
                       stage1_checkpoint, stage2_checkpoint, stage2_config,
                       *, species_by_name=None, assay_by_name=None,
                       stage1_config=None, output_dir=None, prepared=False,
                       max_cells_per_label=100, n_hvg=5000, counts_layer=None,
                       min_genes=1, min_cells=1, query_fit_rows=None,
                       query_fit_cells=2000, kl_divisors=None,
                       initial_state=None, spatial_by_name=None,
                       seed=42, device="cuda", steps_per_dataset=1):
    """Fit the optional transfer workflow with frozen Stage1 and native Stage2.

    All flags off delegates to the original pipeline, without new preprocessing.
    prepared=True explicitly reuses already selected cells/genes/BB embeddings.
    kl_divisors=None uses the observed native gene count, as native NB+KL averaging.
    A per-domain mapping can reproduce an explicitly recorded historical run.
    Query true labels are not used. The monitoring split is not a held-out test.
    steps_per_dataset controls consecutive updates per domain in the optional
    transfer loop; its default of one preserves the original update order.
    """
    from copy import deepcopy
    import torch
    from torch.utils.data import DataLoader
    from brainbeacon.tokenizer import set_seed
    from brainbeacon.pipeline.cell_embedding import apply_stage2_input_mode

    options = _transfer_options(stage2_config)
    if (isinstance(steps_per_dataset, bool) or not isinstance(steps_per_dataset, int)
            or steps_per_dataset < 1):
        raise ValueError("steps_per_dataset must be a positive integer")
    species_by_name, assay_by_name = dict(species_by_name or {}), dict(assay_by_name or {})
    if not any(options[n] for n in ("use_expr", "use_cls", "use_teacher", "use_homo")):
        if steps_per_dataset != 1:
            raise ValueError("steps_per_dataset > 1 applies only to the optional transfer loop")
        if "spatial" in options and options["spatial"] != _transfer_spatial_options():
            raise ValueError("Spatial controls require an optional transfer mode; keep base unchanged")
        bundle = _fit_transfer_legacy(reference, queries, stage2_config, gene_dict_path,
            stage1_checkpoint, stage2_checkpoint, output_dir, stage1_config,
            species_by_name, assay_by_name, device, label_key)
        save_label_transfer(bundle, output_dir)
        return bundle
    if options["recon_scope"] == "none" and not options["use_cls"]:
        raise ValueError("At least reconstruction or reference classification must train the model")
    set_seed(seed, deterministic=True)
    domains, panel = _prepare_transfer_inputs(reference, queries, label_key, gene_dict_path,
        max_cells_per_label, n_hvg, min_genes, min_cells, counts_layer, seed, prepared)
    labels = domains["reference"].obs[label_key].astype(str).to_numpy().copy()
    class_names = np.unique(labels)
    if options["use_cls"] and len(class_names) < 2:
        raise ValueError("Classification requires at least two reference labels")
    first_config = _transfer_stage1_config(stage1_config)
    if "spatial" in options:
        first_config = _transfer_spatial_stage1_config(first_config, options["spatial"])
    _transfer_stage1_embeddings(domains, gene_dict_path, stage1_checkpoint, first_config,
        species_by_name, assay_by_name, device, reuse_prepared=prepared)
    bb_dimension = domains["reference"].obsm["bb_emb"].shape[1]
    projector, statistics = None, {}
    if options["use_expr"] or options["use_teacher"]:
        projector, statistics = _fit_transfer_expression(domains, panel["groups"], options["expr_dim"], seed)
    teacher = {}
    if options["use_teacher"]:
        teacher_classes, teacher = _build_transfer_teacher(domains["reference"].obsm["rna_emb"], labels,
            {n: d.obsm["rna_emb"] for n, d in domains.items() if n != "reference"},
            options["teacher_neighbors"], options["teacher_smoothing"])
        if not np.array_equal(teacher_classes, class_names):
            raise ValueError("Teacher and classification label orders differ")
    for data in domains.values():
        apply_stage2_input_mode(data, stage2_config or {})
    spatial = {n: n != "reference" for n in domains}
    spatial.update(spatial_by_name or {})
    for name, data in domains.items():
        if assay_by_name.get(name, "").lower() == "snrna":
            spatial[name] = False
        if not spatial[name]:
            data.obsm.pop("spatial", None)
    names = ["reference"] + [n for n in queries if options["recon_scope"] == "joint" or options["use_teacher"]]
    if kl_divisors is not None:
        kl_divisors = {n: float(v) for n, v in kl_divisors.items()}
        if any(n not in kl_divisors for n in names) or any(v <= 0 for v in kl_divisors.values()):
            raise ValueError("kl_divisors must provide a positive value for every training domain")
    # Feature computation must not change the native fitting RNG sequence.
    set_seed(seed, deterministic=True)
    dataset = _build_transfer_dataset(domains, labels, class_names, query_fit_rows,
                                      query_fit_cells, seed, names)
    native_cfg = deepcopy(stage2_config or {})
    native_cfg.update(mask_type="hidden", sampling_mode="random", max_batch_size=options["context_size"])
    if "spatial" in options:
        native_cfg.update(use_hidden_pe=options["spatial"]["use_pe"],
                          pe_weight=options["relative_pe"])
    native, native_cfg = _load_transfer_backbone(native_cfg, gene_dict_path, stage2_checkpoint, bb_dimension)
    model = _build_transfer_model(native, options, class_names)
    if initial_state is not None:
        _transfer_restore_initial_state(model, initial_state)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.9)
    loader = DataLoader(dataset, batch_size=None, shuffle=True, num_workers=0)
    history, best, best_loss, best_epoch = [], None, float("inf"), None
    n_queries = len(queries)
    for epoch in range(options["epochs"]):
        model.train()
        if epoch < 5:
            for group in optimizer.param_groups:
                group["lr"] = options["lr"] * (epoch + 1) / 5
        training = []
        for item in loader:
            for _ in range(steps_per_dataset):
                output = model(_transfer_batch(item, device))
                loss, _ = _compute_transfer_loss(model, output, teacher, n_queries, kl_divisors)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                training.append(float(loss.detach()))
        scheduler.step(float(np.mean(training)))
        model.eval()
        monitoring = []
        with torch.no_grad():
            for bag in loader:
                name = bag["domain"]
                item = _transfer_batch(bag, device, dataset.validation_rows[name])
                loss, _ = _compute_transfer_loss(model, model(item), teacher, n_queries, kl_divisors)
                monitoring.append(float(loss))
        value = float(np.mean(monitoring))
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(training)),
                        "monitoring_loss": value, "lr": optimizer.param_groups[0]["lr"]})
        if value <= best_loss:
            best_loss, best_epoch = value, epoch + 1
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 25 == 0 or epoch + 1 == options["epochs"]:
            print(f"Transfer epoch {epoch + 1}: train={np.mean(training):.6f}, monitor={value:.6f}", flush=True)
    if best is None:
        raise RuntimeError("No finite fitted state was recorded")
    model.load_state_dict(best, strict=True)
    model.eval()
    bundle = {"format": "brainbeacon-label-transfer-v1", "legacy": False,
        "model": model, "native_config": native_cfg, "options": options,
        "stage1_config": first_config, "stage1_checkpoint": str(stage1_checkpoint),
        "gene_dict_path": str(gene_dict_path), "class_names": class_names,
        "reference_labels": labels, "reference_z": None,
        "reference_cell_ids": domains["reference"].obs_names.astype(str).to_numpy(),
        "reference_input_norm": None, "panel": panel, "projector": projector,
        "normalization_stats": statistics, "species_by_name": species_by_name,
        "assay_by_name": assay_by_name, "spatial_by_name": spatial,
        "fit_rows": dataset.fit_rows, "fit_cell_ids": {n: domains[n].obs_names[r].astype(str).to_numpy() for n, r in dataset.fit_rows.items()},
        "domain_cell_ids": {n: d.obs_names.astype(str).to_numpy() for n, d in domains.items()},
        "genes_by_domain": {n: d.var_names.astype(str).tolist() for n, d in domains.items()},
        "kl_divisors": kl_divisors, "history": history, "best_epoch": best_epoch,
        "seed": seed, "prepared_inputs": prepared, "query_truth_used": False,
        "steps_per_dataset": steps_per_dataset}
    bundle["reference_z"] = _encode_transfer_arrays(bundle, domains["reference"], "reference", device)
    if output_dir is not None:
        save_label_transfer(bundle, output_dir)
    return bundle


def _encode_transfer_arrays(bundle, data, cohort_name, device):
    """Encode aligned arrays with fixed random contexts and tail padding."""
    import torch

    model = bundle["model"].to(device).eval()
    context = bundle["options"]["context_size"]
    n = data.n_obs
    if not n:
        raise ValueError("Cannot encode an empty cohort")
    order = np.random.default_rng(42).permutation(n)
    latent_dimension = model.native.latent.get_layer("vae").hid_2mu.out_features
    result = np.empty((n, latent_dimension), dtype=np.float32)
    coords = _transfer_coordinates(data) if bundle["spatial_by_name"].get(cohort_name, cohort_name != "reference") else np.full((n, 2), -1.0, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, context):
            wanted = order[start:start + context]
            rows = np.concatenate([wanted, np.resize(order, context - len(wanted))]) if len(wanted) < context else wanted
            item = {"bb_emb": torch.as_tensor(np.asarray(data.obsm["bb_emb"])[rows], dtype=torch.float32, device=device),
                    "coord": torch.as_tensor(coords[rows], dtype=torch.float32, device=device)}
            if bundle["options"]["use_expr"]:
                item["rna_emb"] = torch.as_tensor(np.asarray(data.obsm["rna_emb"])[rows], dtype=torch.float32, device=device)
            result[wanted] = model(item, encode_only=True)["latent"][:len(wanted)].cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Encoded Stage2 latents contain nonfinite values")
    return result


def encode_label_transfer(bundle, adata, *, cohort_name="query", species=None,
                          assay="stereo", prepared=False, device="cuda"):
    """Encode one full cohort using the saved panel/projector/model.

    Pass a whole slice, not an external mini-batch: normalization and coordinates
    are cohort-wide. Internal transformer contexts are handled here. A saved
    cohort name must retain the saved cells and order. Use a new name for a new
    complete slice; its normalization is fitted without any true labels.
    prepared=True explicitly accepts a BB cache on the saved native gene panel.
    """
    from brainbeacon.pipeline.cell_embedding import apply_stage2_input_mode, run_stage2_pipeline

    if bundle["legacy"]:
        domains = {cohort_name: adata.copy()}
        species_map = {cohort_name: species or bundle["species_by_name"].get(cohort_name)}
        assay_map = {cohort_name: assay}
        _transfer_stage1_embeddings(domains, bundle["gene_dict_path"], bundle["stage1_checkpoint"],
            bundle["stage1_config"], species_map, assay_map, device, reuse_prepared=prepared, preserve_panel=False)
        return run_stage2_pipeline(domains[cohort_name], bundle["stage1_checkpoint"],
            bundle["native_checkpoint"], config=dict(bundle["native_config"], fit_only=False), do_fit=False, device=device)
    dictionary = _transfer_dictionary(bundle["gene_dict_path"])
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Cell and gene IDs must be unique")
    data = adata[:, adata.var_names.isin(dictionary.index)].copy()
    data.var = dictionary.loc[data.var_names].copy()
    groups = bundle["panel"]["groups"]
    keep = data.var.homo_connect_id.astype(str).isin(groups).to_numpy()
    if "mean_stereo" in data.var:
        mean = pd.to_numeric(data.var.mean_stereo, errors="coerce").to_numpy()
        keep &= np.isfinite(mean) & (mean > 0)
    if cohort_name == "reference":
        keep &= data.var_names.isin(bundle["panel"]["source_genes"])
    data = data[:, keep].copy()
    if set(data.var.homo_connect_id.astype(str)) != set(groups):
        raise ValueError("The query does not cover every saved HOMO group")
    if cohort_name in bundle["domain_cell_ids"]:
        expected_ids = bundle["domain_cell_ids"][cohort_name]
        if not np.array_equal(data.obs_names.astype(str), expected_ids):
            if prepared:
                raise ValueError("Prepared caches require the original full cell list and order")
            positions = data.obs_names.get_indexer(expected_ids)
            if (positions < 0).any():
                raise ValueError("A saved cohort name requires all original retained cells")
            data = data[positions].copy()
        expected_genes = bundle["genes_by_domain"][cohort_name]
        if data.var_names.astype(str).tolist() != expected_genes:
            raise ValueError("A saved cohort name requires its original native gene panel and order")
    domains = {cohort_name: data}
    if assay.lower() == "snrna":
        data.obsm.pop("spatial", None)
    _transfer_stage1_embeddings(domains, bundle["gene_dict_path"], bundle["stage1_checkpoint"],
        bundle["stage1_config"], {cohort_name: species or bundle["species_by_name"].get(cohort_name)},
        {cohort_name: assay}, device, reuse_prepared=prepared)
    if bundle["options"]["use_expr"]:
        stats = bundle["normalization_stats"].get(cohort_name)
        matrix, _ = _transfer_expression_matrix(data, groups, stats)
        data.obsm["rna_emb"] = bundle["projector"].transform(matrix).astype(np.float32)
    apply_stage2_input_mode(data, bundle["native_config"])
    data.obsm["X_emb"] = _encode_transfer_arrays(bundle, data, cohort_name, device)
    return data


def predict_label_transfer(bundle, adata, *, pred_key="label_pred", neighbors=50,
                           cohort_name="query", species=None, assay="stereo",
                           prepared=False, device="cuda"):
    """Use the unchanged ordinary cosine KNN readout on native Stage2 latents."""
    if bundle["reference_z"] is None or bundle["reference_labels"] is None:
        raise ValueError("This bundle does not contain a fitted reference readout")
    if not 0 < neighbors <= len(bundle["reference_z"]):
        raise ValueError("Invalid readout neighbor count")
    result = encode_label_transfer(bundle, adata, cohort_name=cohort_name, species=species,
        assay=assay, prepared=prepared, device=device)
    result.obs[pred_key] = run_label_transfer(bundle["reference_z"], bundle["reference_labels"],
        result.obsm["X_emb"], method="native", K=neighbors, metric="cosine", weight_mode="distance")
    return result


def _transfer_file_sha256(path):
    """Hash files incrementally, including large model checkpoints."""
    import hashlib

    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save_label_transfer(bundle, output_dir, overwrite=False):
    """Save parameters and the complete preprocessing/readout assets together."""
    import json
    import joblib
    import shutil
    import torch
    from pathlib import Path

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    names = ["transfer_model.pt", "transfer_assets.joblib", "transfer_manifest.json", "transfer_config.json"]
    already_native = bundle["legacy"] and Path(bundle["native_checkpoint"]).resolve() == (directory / names[0]).resolve()
    protected = names[1:] if already_native else names
    if not overwrite and any((directory / n).exists() for n in protected):
        raise FileExistsError("The transfer output already exists; choose a new directory")
    checkpoint = directory / names[0]
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    if bundle["legacy"]:
        if not already_native:
            shutil.copyfile(bundle["native_checkpoint"], temporary)
    else:
        runtime = {n: {k: getattr(m, k) for k in ("step_count", "kl_weight") if hasattr(m, k)}
                   for n, m in bundle["model"].native.latent.named_modules()
                   if hasattr(m, "step_count") or hasattr(m, "kl_weight")}
        payload = {"format": bundle["format"],
                   "model_state_dict": {k: v.detach().cpu() for k, v in bundle["model"].state_dict().items()},
                   "vae_runtime": runtime}
        torch.save(payload, temporary)
    if not already_native:
        temporary.replace(checkpoint)
    assets = {k: v for k, v in bundle.items() if k not in {"model", "legacy_result", "native_checkpoint"}}
    assets_path = directory / names[1]
    asset_temp = assets_path.with_name(assets_path.name + ".tmp")
    joblib.dump(assets, asset_temp)
    asset_temp.replace(assets_path)
    config = {"options": bundle["options"], "native_config": bundle["native_config"],
              "stage1_config": bundle["stage1_config"], "kl_divisors": bundle.get("kl_divisors"),
              "seed": bundle.get("seed"), "best_epoch": bundle.get("best_epoch"),
              "legacy": bundle["legacy"], "query_truth_used": False}
    (directory / names[3]).write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest = {"format": bundle["format"], "legacy": bundle["legacy"],
                "files": {n: _transfer_file_sha256(directory / n) for n in (names[0], names[1], names[3])},
                "gene_dict_sha256": _transfer_file_sha256(bundle["gene_dict_path"]),
                "stage1_checkpoint_sha256": _transfer_file_sha256(bundle["stage1_checkpoint"]) if bundle["stage1_checkpoint"] and Path(bundle["stage1_checkpoint"]).is_file() else None}
    (directory / names[2]).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return directory


def load_label_transfer(output_dir, *, device="cuda", gene_dict_path=None, stage1_checkpoint=None):
    """Restore the same task model and assets; never use the generic loader."""
    import json
    import joblib
    import torch
    from pathlib import Path

    directory = Path(output_dir)
    manifest = json.loads((directory / "transfer_manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "brainbeacon-label-transfer-v1":
        raise ValueError("Unrecognized transfer checkpoint format")
    for name, expected in manifest["files"].items():
        path = directory / name
        path.resolve().relative_to(directory.resolve())
        if _transfer_file_sha256(path) != expected:
            raise ValueError(f"Transfer artifact checksum mismatch: {name}")
    bundle = joblib.load(directory / "transfer_assets.joblib")
    if gene_dict_path is not None:
        bundle["gene_dict_path"] = str(gene_dict_path)
    if stage1_checkpoint is not None:
        bundle["stage1_checkpoint"] = str(stage1_checkpoint)
    if _transfer_file_sha256(bundle["gene_dict_path"]) != manifest["gene_dict_sha256"]:
        raise ValueError("The canonical gene vocabulary has changed")
    stored_stage1 = Path(bundle["stage1_checkpoint"])
    if manifest["stage1_checkpoint_sha256"] is not None and stored_stage1.is_file():
        if _transfer_file_sha256(stored_stage1) != manifest["stage1_checkpoint_sha256"]:
            raise ValueError("The Stage1 checkpoint has changed")
    if bundle["legacy"]:
        bundle["native_checkpoint"] = str(directory / "transfer_model.pt")
        bundle["model"] = None
        return bundle
    with torch.random.fork_rng(devices=[]):
        native, _ = _load_transfer_backbone(bundle["native_config"], bundle["gene_dict_path"], None,
                                          bundle["native_config"]["bb_emb_dim"])
        model = _build_transfer_model(native, bundle["options"], bundle["class_names"])
    payload = torch.load(directory / "transfer_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    modules = dict(model.native.latent.named_modules())
    for name, values in payload.get("vae_runtime", {}).items():
        for key, value in values.items():
            setattr(modules[name], key, value)
    bundle["model"] = model.to(device).eval()
    return bundle
