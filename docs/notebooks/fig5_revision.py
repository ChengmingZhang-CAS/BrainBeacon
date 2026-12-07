"""Recompute Fig. 5J and Fig. 5N from frozen, pre-score BrainBeacon outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, wilcoxon

TARGETS = (
    "Cfap410", "Clu", "Dpp6", "Fasn", "Flcn", "Gfap", "Lrrk2",
    "Ndufaf2", "Rbfox3", "Rraga", "Sh3gl2", "Srf", "Stk39", "Tbk1",
)
FITS = {"A": ["A_all14"], "B": [f"B_{i:02d}_{gene}" for i, gene in enumerate(TARGETS, 1)]}
PANELS = {"hvg50": 50, "hvg100": 100, "all248": 248}
GROUPS = {"direct": "edited", "neighbor": "unedited"}
REFERENCE_SHA256 = "0de1fb065fa86f763704dbb287d73b7d4971845839da9c32aa6f5adb3ec50757"
REGRESSION_SHA256 = "0587de4101511b1abb73d0fcf2906fd030d583a76e49793c10b273a298d87bc3"
PANELS_SHA256 = "688ab5268c195515e487ff6e459a93835f724723d2728ea6683ffd413a55643e"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_file(path, digest):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    if hasher.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def cosines(vector, axes):
    norm = np.linalg.norm(vector) * np.linalg.norm(axes, axis=1)
    if np.any(norm <= 1e-12):
        raise ValueError("Undefined cosine for this response vector.")
    return np.clip(axes @ vector / norm, -1, 1)


def fit_cosines(directory, arm, fit_id):
    folder = directory / fit_id
    receipt = load_json(folder / "latent_inputs.receipt.json")
    if receipt["status"] != "verified" or receipt["arm"] != arm or receipt["fit_id"] != fit_id:
        raise ValueError(f"Expected a verified strict-context fit for {fit_id}.")
    archive = verified_file(folder / "latent_inputs.npz", receipt["artifact"]["sha256"])
    genes = TARGETS if arm == "A" else (fit_id.split("_", 2)[2],)
    scores = {}
    with np.load(archive, allow_pickle=False) as data:
        if (
            data["contract_version"].item() != "two_arm14_latent_v1"
            or data["fit_id"].item() != fit_id
            or tuple(data["target_genes"]) != TARGETS
            or tuple(data["prediction_genes"]) != genes
            or len(np.unique(data["source_ids"])) != 96
        ):
            raise ValueError(f"Latent axes differ for {fit_id}.")
        virtual_sources = data["virtual_source"].astype(np.float64)
        linear_sources = data["linear_source"].astype(np.float64)
        reference_axes = {}
        for i, (gene, variant) in enumerate(zip(genes, data["prediction_variants"])):
            baseline = data[f"{variant}_baseline_source"].astype(np.float64)
            if variant not in reference_axes:
                reference_control = data[f"{variant}_reference_source"].astype(np.float64).mean(axis=0)
                reference_axes[variant] = np.stack([
                    data[f"{variant}_wet_{j:02d}_latent"].astype(np.float64).mean(axis=0)
                    - reference_control
                    for j in range(len(TARGETS))
                ])
            virtual = (virtual_sources[i] - baseline).mean(axis=0)
            linear = (linear_sources[i] - baseline).mean(axis=0)
            scores[gene] = np.stack([
                cosines(virtual, reference_axes[variant]),
                cosines(linear, reference_axes[variant]),
            ])
    return scores


def score_fig5j(directory):
    """Return paired per-target cosines and the two holdout summaries."""
    pairs, summary = [], []
    rng = np.random.default_rng(20260925)
    indices = np.arange(len(TARGETS))
    permutations = []
    while len(permutations) < 120:
        permuted = rng.permutation(indices)
        if np.all(permuted != indices):
            permutations.append(permuted)

    for arm, fit_ids in FITS.items():
        label = {"A": "Joint holdout", "B": "Per-target holdout"}[arm]
        rows = {}
        for fit_id in fit_ids:
            rows.update(fit_cosines(directory, arm, fit_id))
        matrix = np.stack([rows[gene] for gene in TARGETS])
        brainbeacon, linear = matrix[indices, :, indices].T
        null = np.median(matrix[indices[None, :], 0, permutations], axis=1)
        summary.append({
            "holdout": label,
            "brainbeacon_median": np.median(brainbeacon),
            "linear_median": np.median(linear),
            "paired_p": wilcoxon(brainbeacon, linear, alternative="greater", method="exact").pvalue,
            "wrong_label_p": (1 + np.count_nonzero(null >= np.median(brainbeacon))) / (1 + len(null)),
        })
        for i, gene in enumerate(TARGETS):
            pairs.append({"holdout": label, "gene": gene, "BrainBeacon": brainbeacon[i], "Linear": linear[i]})
    return pd.DataFrame(pairs), pd.DataFrame(summary)


def predicted_log_counts(path, digest, cells, genes):
    with np.load(verified_file(path, digest), allow_pickle=False) as data:
        counts = data["X_pred"].astype(np.float64)
        if (
            not np.array_equal(data["cell_ids"], cells)
            or not np.array_equal(data["gene_ids"], genes)
            or counts.shape != (902, 347)
            or not (np.isfinite(counts).all() and np.all(counts >= 0))
        ):
            raise ValueError(f"Invalid cell-by-gene decoder counts in {path.name}.")
        return np.log1p(counts)


def score_fig5n(directory, *, fresh_manifest=None):
    """Return raw-log1p metrics per mask and the Fig. 5N gene vectors."""
    seal = load_json(directory / "brainbeacon" / "PREDICTION_SEAL.json")
    if fresh_manifest is None:
        arm = "alpha_0p5"
        digests = {"dataset.npz": REFERENCE_SHA256, "BSA_only_OLS.npz": REGRESSION_SHA256,
                   "panel_membership.csv": PANELS_SHA256}
    else:
        evidence = load_json(fresh_manifest)
        arm, digests = evidence["arm"], evidence["files_sha256"]
        verified_file(directory / "brainbeacon/PREDICTION_SEAL.json", digests["PREDICTION_SEAL.json"])
    if (
        seal["status"] != "PASS_PREDICTION_SEAL_BEFORE_ROI_OSM_SCORING"
        or seal["target_osm_counts_read"]
        or seal["arm"] != arm
    ):
        raise ValueError("Expected the BrainBeacon fit selected on outside-ROI development cells.")
    masks_path = verified_file(directory / "bsa_masks.npz", seal["target_bsa_masks_sha256"])
    with np.load(masks_path, allow_pickle=False) as masks:
        cells, genes = masks["cell_ids"], masks["gene_ids"]
        fractions, seeds = masks["fraction_pct"], masks["mask_seed"]
        direct, unedited = masks["direct_mask"], masks["neighbor_mask"]
        positions = masks["global_indices"]
    if (
        direct.shape != (30, 902)
        or direct.dtype != bool
        or unedited.dtype != bool
        or not np.array_equal(unedited, ~direct)
        or not np.array_equal(fractions, np.repeat([30, 60, 90], 10))
        or not np.array_equal(seeds, np.tile(np.arange(10), 3))
    ):
        raise ValueError("Expected the 30 fixed masks over the 902 evaluation BSA cells.")

    folder = directory / "brainbeacon" / "selected"
    entries = seal["prediction_files"]
    if [entry["row"] for entry in entries] != list(range(-1, 30)):
        raise ValueError("The prediction archive must contain the baseline and every mask.")
    baseline = predicted_log_counts(folder / "baseline_predictions.npz", entries[0]["selected_sha256"], cells, genes)
    effects = {group: [] for group in GROUPS}
    for i, entry in enumerate(entries[1:]):
        perturbed = predicted_log_counts(folder / f"predictions_{i:02d}.npz", entry["selected_sha256"], cells, genes)
        delta = perturbed - baseline
        effects["direct"].append(delta[direct[i]].mean(axis=0))
        effects["neighbor"].append(delta[unedited[i]].mean(axis=0))
    models = {"BrainBeacon": {group: np.stack(values) for group, values in effects.items()}}

    regression = verified_file(directory / "BSA_only_OLS.npz", digests["BSA_only_OLS.npz"])
    with np.load(regression, allow_pickle=False) as ols:
        for key, expected in (("gene_ids", genes), ("fraction_pct", fractions), ("mask_seed", seeds)):
            if not np.array_equal(ols[key], expected):
                raise ValueError(f"The regression baseline {key} does not match the evaluation.")
        models["Control-only regression"] = {group: ols[f"{group}_delta"] for group in GROUPS}
    linear = models["Control-only regression"]
    if linear["direct"].shape != (30, 347) or not np.array_equal(linear["direct"], linear["neighbor"]):
        raise ValueError("The regression baseline must use one response vector per mask for both groups.")

    # The observed ROI is opened only after all predicted responses have been computed.
    reference = verified_file(directory / "dataset.npz", digests["dataset.npz"])
    with np.load(reference, allow_pickle=False) as data:
        bsa, osm = data["control_indices"], data["reference_indices"]
        if (
            len(bsa) != 902
            or len(osm) != 2125
            or np.intersect1d(bsa, osm).size
            or not np.array_equal(data["gene_ids"], genes)
            or not np.array_equal(data["cell_ids"][bsa], cells)
            or not np.array_equal(bsa, positions)
        ):
            raise ValueError("The measured BSA and OSM ROI axes differ from the prediction case.")
        counts = data["counts"].astype(np.float64)
        observed = np.log1p(counts[osm]).mean(axis=0) - np.log1p(counts[bsa]).mean(axis=0)
        target = np.flatnonzero(data["target_mask"]).item()

    members = pd.read_csv(verified_file(directory / "panel_membership.csv", digests["panel_membership.csv"]))
    panels = {}
    for panel, size in PANELS.items():
        subset = members[members["panel_id"] == panel]
        index = subset["gene_index"].to_numpy(dtype=int)
        if len(np.unique(index)) != size or target in index or not np.array_equal(genes[index], subset["gene_id"]):
            raise ValueError(f"The {panel} panel does not match the BSA-defined gene set.")
        panels[panel] = index

    scores = []
    for model, groups in models.items():
        for group, predictions in groups.items():
            for panel, gene_index in panels.items():
                truth = observed[gene_index]
                for fraction, seed, prediction in zip(fractions, seeds, predictions[:, gene_index]):
                    valid = (truth != 0) & (prediction != 0)
                    scores.append({
                        "model": model, "group": GROUPS[group], "panel": panel,
                        "fraction_pct": fraction, "mask_seed": seed,
                        "direction": np.mean(np.sign(truth[valid]) == np.sign(prediction[valid])),
                        "pcc": np.corrcoef(truth, prediction)[0, 1],
                        "rmse": np.sqrt(np.mean((truth - prediction) ** 2)),
                    })
    index = panels["hvg100"]
    main = fractions == 60
    sources = {
        "Experimental": ([-1], observed[None, index]),
        "Virtual (direct)": (seeds[main], models["BrainBeacon"]["direct"][main][:, index]),
        "Virtual (context)": (seeds[main], models["BrainBeacon"]["neighbor"][main][:, index]),
        "Control-only regression": (seeds[main], linear["direct"][main][:, index]),
    }
    vectors = pd.concat([
        pd.DataFrame({
            "source": name,
            "mask_seed": np.repeat(source_seeds, len(index)),
            "gene_id": np.tile(genes[index], len(source_seeds)),
            "delta_log1p": values.ravel(),
        })
        for name, (source_seeds, values) in sources.items()
    ], ignore_index=True)
    return pd.DataFrame(scores), vectors


def fig5n_density(vectors, grid):
    """Normalize each source and mask across genes, then pool within each source."""
    means_square = vectors.assign(square=vectors["delta_log1p"] ** 2).groupby(["source", "mask_seed"])["square"]
    amplitudes = np.sqrt(means_square.transform("mean"))
    transformed = vectors.assign(normalized=np.arcsinh(vectors["delta_log1p"] / amplitudes))
    curves = {}
    for name, group in transformed.groupby("source", sort=False):
        bandwidth = "scott" if name == "Experimental" else 0.4
        curves[name] = gaussian_kde(group["normalized"], bw_method=bandwidth)(grid)
    return pd.DataFrame(curves, index=grid)
