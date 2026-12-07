"""Build the Fig. 5N spatial split and regression from the original count matrix."""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(extractor, protocol, workspace, raw, roi, design):
    extract = load_module("fig5n_extract", extractor)
    extract.SOURCE, extract.ROI_CACHE, extract.CASE, extract.OUT = raw, roi, design, workspace
    sys.argv = [str(extractor), str(protocol)]
    extract.main()
    inputs = workspace / "inputs"
    target = workspace / "target_input"
    target.mkdir()
    with np.load(design, allow_pickle=False) as axes:
        bsa = axes["control_indices"]
        cells = axes["cell_ids"][bsa].astype(str)
        genes = axes["gene_ids"].astype(str)
        coordinates = axes["coordinates"][bsa]
    counts, measured_xy = roi_counts(extract, raw, cells, genes)
    if not np.array_equal(measured_xy.astype(coordinates.dtype), coordinates):
        raise ValueError("BSA evaluation coordinates differ from the spatial design.")
    extract.save(target / "inference_input.npz", cell_ids=cells, gene_ids=genes, counts=counts,
                 coordinates=coordinates, global_indices=bsa)
    fractions = np.repeat([30, 60, 90], 10)
    seeds = np.tile(np.arange(10), 3)
    candidate = np.stack([
        np.isin(cells, np.random.default_rng(seed).choice(cells, (len(cells)*fraction+99)//100, replace=False))
        for fraction, seed in zip(fractions, seeds)
    ])
    edit = np.asarray(2.62, dtype=np.float32)
    direct = candidate & (counts[:, 218] < edit)
    extract.save(target / "bsa_masks.npz", cell_ids=cells, gene_ids=genes, global_indices=bsa,
                 candidate_mask=candidate, direct_mask=direct, neighbor_mask=~direct,
                 fraction_pct=fractions, mask_seed=seeds, edit_value=edit, target_mask=genes == "ENSMUSG00000022146")

    manifest_path = inputs / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, archived in manifest["target_bsa_artifacts"].items():
        generated = target / name
        with np.load(generated, allow_pickle=False) as result, np.load(archived["path"], allow_pickle=False) as reference:
            if set(result.files) != set(reference.files) or any(
                not np.array_equal(result[name], reference[name]) for name in result.files
            ):
                raise ValueError(f"The rebuilt {name} differs from the original evaluation inputs.")
        archived.update(path=str(generated), sha256=extract.sha(generated))
    # This workspace owns the fresh manifest. Record only inputs generated from this run.
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    with np.load(inputs / "BSA_fit.npz", allow_pickle=False) as fit:
        outside = np.log1p(fit["baseline_counts"].astype(np.float64))
    centered = outside - outside.mean(axis=0)
    x = centered[:, 218]
    if x @ x <= 0:
        raise ValueError("Osmr has no variation in the outside-ROI BSA fit block.")
    slope = x @ centered / (x @ x)
    slope[218] = 0
    bsa_osmr = np.log1p(counts[:, 218].astype(np.float64))
    shifts = [np.mean(np.log1p(float(edit)) - bsa_osmr[mask]) for mask in direct]
    reg = np.asarray([shift*slope for shift in shifts])
    extract.save(target / "BSA_only_OLS.npz", gene_ids=genes, fraction_pct=fractions,
                 mask_seed=seeds, direct_delta=reg, neighbor_delta=reg)
    print(f"Fig. 5N raw preparation complete: {workspace}", flush=True)


def roi_counts(extract, source, cells, genes):
    with h5py.File(source, "r") as handle:
        ids = extract.strings(handle["obs/_index"])
        if not np.array_equal(genes, extract.strings(handle["var/gene_id"])):
            raise ValueError("The measured gene axis differs from the spatial design.")
        index = {cell: i for i, cell in enumerate(ids)}
        rows = np.asarray([index[cell] for cell in cells])
        order = np.argsort(rows)
        inverse = np.argsort(order)
        counts = extract.read_selected_rows(handle["X"], rows[order], len(genes))[inverse].astype(np.float32)
        coordinates = handle["obsm/spatial"][rows[order]][inverse]
    return counts, coordinates


def measured_roi(extractor, workspace, raw, design, prediction_seal):
    # Decode measured OSM evaluation counts only after target predictions are sealed.
    seal = json.loads(prediction_seal.read_text())
    if seal["status"] != "PASS_PREDICTION_SEAL_BEFORE_ROI_OSM_SCORING" or seal["target_osm_counts_read"]:
        raise ValueError("Observed ROI counts require a completed, sealed inference run.")
    extract = load_module("fig5n_extract", extractor)
    with np.load(design, allow_pickle=False) as data:
        axes = {k: data[k] for k in ("cell_ids", "gene_ids", "control_indices", "reference_indices", "target_mask")}
    counts, _ = roi_counts(extract, raw, axes["cell_ids"].astype(str), axes["gene_ids"].astype(str))
    target = workspace / "target_input"
    with np.load(target / "inference_input.npz", allow_pickle=False) as bsa:
        if not np.array_equal(bsa["counts"], counts[axes["control_indices"]]):
            raise ValueError("The BSA counts changed between inference and scoring.")
    extract.save(target / "dataset.npz", counts=counts, **axes)
    control = counts[axes["control_indices"]].astype(np.float64)
    eligible = np.flatnonzero(((control > 0).mean(axis=0) >= 0.05) & ~axes["target_mask"])
    library = control.sum(axis=1, keepdims=True)
    variance = np.log1p(control * np.median(library) / library).var(axis=0, ddof=1)
    ranks = eligible[np.argsort(-variance[eligible], kind="stable")]
    if len(ranks) != 248:
        raise ValueError("Unexpected number of BSA-eligible genes.")
    with (target / "panel_membership.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel_id", "gene_index", "gene_id"])
        for panel, size in {"hvg50": 50, "hvg100": 100, "all248": 248}.items():
            writer.writerows((panel, i, axes["gene_ids"][i]) for i in ranks[:size])
    (target / "brainbeacon").symlink_to(prediction_seal.parent, target_is_directory=True)
    files = {name: extract.sha(target / name) for name in ("dataset.npz", "BSA_only_OLS.npz", "panel_membership.csv")}
    files["PREDICTION_SEAL.json"] = extract.sha(prediction_seal)
    extract.write(target / "scoring_manifest.json", {"arm": seal["arm"], "files_sha256": files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    for name in ("extractor", "protocol", "workspace", "raw", "roi", "design"):
        prep.add_argument(name, type=lambda value: Path(value).resolve())
    measured = sub.add_parser("measured-roi")
    for name in ("extractor", "workspace", "raw", "design", "prediction_seal"):
        measured.add_argument(name, type=lambda value: Path(value).resolve())
    args = vars(parser.parse_args())
    phase = args.pop("phase")
    if phase == "prepare":
        prepare(**args)
    else:
        measured_roi(**args)


if __name__ == "__main__":
    main()
