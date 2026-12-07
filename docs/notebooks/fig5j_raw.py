"""Prepare Fig. 5J from the original Shen count matrix and fit each holdout arm."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

TARGETS = {
    "sgrna_cfap410": "Cfap410", "sgrna_clu": "Clu", "sgrna_dpp5": "Dpp6",
    "sgrna_fasn": "Fasn", "sgrna_flcn": "Flcn", "sgrna_gfap": "Gfap",
    "sgrna_lrrk2": "Lrrk2", "sgrna_ndufaf": "Ndufaf2", "sgrna_rbfox": "Rbfox3",
    "sgrna_rraga": "Rraga", "sgrna_sh3gl2": "Sh3gl2", "sgrna_srf": "Srf",
    "sgrna_stk39": "Stk39", "sgrna_tbk1": "Tbk1",
}
GUIDES = {**TARGETS, "sgrna_trem2": "Trem2", "sgrna_c9orf72": "C9orf72", "sgrna_oligo2": "Olig2"}
MSAFE = "sgrna_msafe"
SLICE = "GSM9659883_B03018A2"
FIT_IDS = ["A_all14", *(f"B_{i:02d}_{gene}" for i, gene in enumerate(TARGETS.values(), 1))]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
    return path


def raw_inputs(model, directory, identity):
    original = model["inputs"]
    raw = ad.read_h5ad(original["raw_adata"]["path"], backed="r")
    dictionary = ad.read_h5ad(original["gene_dict"]["path"])
    try:
        obs_ids = raw.obs_names.astype(str).tolist()
        var_ids = raw.var_names.astype(str).tolist()
        labels = raw.obs["guide_label"].astype(str).tolist()
        lists = raw.obs["guide_list"].astype(str).tolist()
        rows, source, source_rows = [], [], []
        by_guide = {guide: [] for guide in TARGETS}
        pure_wet = {guide: [] for guide in TARGETS}
        for i, (cell, raw_label, raw_guides) in enumerate(zip(obs_ids, labels, lists)):
            label = raw_label.casefold()
            detected = {x.strip().casefold() for x in raw_guides.split(";") if x.strip()}
            matches = {"neg": not detected, "multiple": len(detected) >= 2}
            if (detected - GUIDES.keys() - {MSAFE}) or not matches.get(label, detected == {label}):
                raise ValueError(f"Unexpected guide annotation at row {i}.")
            pure = label == MSAFE
            if pure:
                source.append(cell)
                source_rows.append(i)
            for guide in detected & TARGETS.keys():
                by_guide[guide].append(cell)
                if label == guide:
                    pure_wet[guide].append(cell)
            role = "msafe" if pure else ("negative_control" if label == "neg" else "perturbed")
            rows.append({"cell_id": cell, "slice_id": SLICE, "raw_guide_label": raw_label,
                         "raw_guide_list": raw_guides, "role": role, "validated_pure": pure or label == "neg",
                         "guide_ids": sorted(detected - {MSAFE})})

        mouse = dictionary.var[dictionary.var["species"].astype(str).str.lower().eq("mouse")]
        lookup, symbols = {}, {}
        for ensembl, symbol in zip(mouse.index.astype(str), mouse["gene_symbol"].astype(str)):
            key = symbol.strip().lower()
            if key and key != "nan" and key not in lookup:
                lookup[key], symbols[ensembl] = ensembl, symbol
        raw_symbols = raw.var["gene_symbol"].astype(str).tolist() if "gene_symbol" in raw.var else var_ids
        mapped = [lookup.get(symbol.lower(), "") for symbol in raw_symbols]
        axis = list(dict.fromkeys(gene for gene in mapped if gene))
        index = {gene: i for i, gene in enumerate(axis)}
        raw_map = np.array([index.get(gene, -1) for gene in mapped])
        valid = np.flatnonzero(raw_map >= 0)
        collapse = sparse.csr_matrix(
            (np.ones(len(valid), dtype=np.float32), (valid, raw_map[valid])),
            shape=(len(var_ids), len(axis)),
        )
        source_counts = sparse.csr_matrix(raw.X[np.asarray(source_rows), :], dtype=np.float32) @ collapse
    finally:
        raw.file.close()

    guide_annotations = {g: {"target_gene": name} for g, name in GUIDES.items()}
    catalog = [{"canonical": gene, "aliases": [], "ensembl_ids": [lookup[gene.casefold()]]}
               for gene in sorted(GUIDES.values())]
    targets = []
    for guide, gene in TARGETS.items():
        ensembl = lookup[gene.casefold()]
        values = source_counts[:, index[ensembl]].toarray().ravel()
        positive = [cell for cell, value in zip(source, values) if value > 0]
        targets.append({"gene": gene, "ensembl": ensembl, "guide_id": guide, "guide_labels": [guide],
                        "aliases": [], "assignment_ids": by_guide[guide], "pure_wet_ids": pure_wet[guide],
                        "wet_ids": pure_wet[guide], "positive_source_ids": positive,
                        "registered_positive_source_count": len(positive), "raw_positive_source_counts": values.tolist(),
                        "infer_variant": "cfap410" if gene == "Cfap410" else "standard"})
    excluded = set().union(*map(set, by_guide.values()))
    if (len(obs_ids), len(var_ids), len(axis), len(source), len(excluded)) != (123921, 29275, 24347, 96, 3500):
        raise ValueError("Raw chip or target axes differ from Fig. 5J.")
    mapping = {"schema": "legacy_mouse_symbol_first_sum_mapping_v1",
               "model_axis": axis, "raw_to_model_index": raw_map.tolist(),
               "raw_var_ids": var_ids, "raw_ids": var_ids, "raw_symbols": raw_symbols,
               "gene_symbols": [symbols[g] for g in axis], "raw_adata": original["raw_adata"],
               "gene_dict": original["gene_dict"], "author_sequence_mapping_verified": False,
               "policy": "raw gene_symbol lower; mouse dictionary stripped/lower first match; "
                         "output first encountered model gene; sum raw duplicate columns"}
    generated = {
        "raw_metadata": {"obs_ids": obs_ids, "var_ids": var_ids, "guide_labels": labels, "guide_lists": lists},
        "raw_model_mapping": mapping,
        "readout_gene_axis": {"schema": "model_axis_v1", "gene_axis": axis, "n_genes": len(axis),
                              "gene_symbols": mapping["gene_symbols"], "frozen_before_prediction": True},
        "full_cell_manifest": {"schema": "two_arm14_full_rows_v1", "rows": rows,
                               "guide_annotations": guide_annotations, "gene_catalog": catalog,
                               "mapping_authority_verified": False},
        "quarantine_manifest": {"quarantined_ids": [], "count": 0},
    }
    files = {key: identity(write(directory / f"{key}.json", value)) for key, value in generated.items()}
    inputs = {**original, **files}
    variant_path = directory / "cfap410_dictionary.h5ad"
    mean_patch = [lookup[gene] for gene in ("cfap410", "c9orf72")]
    dictionary.var.loc[mean_patch, "mean_stereo"] = 1.0
    dictionary.write_h5ad(variant_path, compression="lzf")
    variants = {
        "standard": {"gene_dict": original["gene_dict"], "eval_batch_size": 30000, "mean_patch_ensembl": []},
        "cfap410": {"gene_dict": identity(variant_path), "eval_batch_size": 20000, "mean_patch_ensembl": mean_patch},
    }
    cohort = {"schema": "two_arm14_cohort_v1", "slice_id": SLICE, "raw_ids": obs_ids, "source_ids": source,
              "quarantine_ids": [], "targets": targets, "guide_annotations": guide_annotations,
              "gene_catalog": catalog, "mapping_policy": {"author_mapping_verified": False,
                  "source": "explicit historical GUIDE_TARGET analytical mapping", "guide_labels_casefold": True,
                  "multi_guide_union": True, "old1094_quarantine_reused": False,
                  "priority": ["canonical", "alias", "ensembl"], "guide_id_is_not_gene": True,
                  "fail_closed_on_unresolved": True},
              "fit_seed": 20260715, "inference_seed": 20260730, "linear_seed": 20260730,
              "random_seed": 20260925, "random_permutations": 120,
              "arm_a_excluded_ids": [c for c in obs_ids if c in excluded],
              "arm_a_candidate_ids": [c for c in obs_ids if c not in excluded],
              "model_axis": axis, "model_gene_count": len(axis), "raw_model_mapping": inputs["raw_model_mapping"],
              "model_axis_file": inputs["readout_gene_axis"], "inference_variants": variants,
              "inputs": {k: inputs[k] for k in [*files, "raw_adata", "gene_dict"]}}
    return write(directory / "cohort.json", cohort), inputs, variants


def prepare(template, workspace):
    model = read(template)
    release = template.parent
    sys.path.insert(0, str(release / "driver"))
    from run_two_arm import PINNED, identity

    for key, digest in PINNED.items():
        if identity(Path(model["inputs"][key]["path"]))["sha256"] != digest:
            raise ValueError(f"{key} differs from the Fig. 5J input.")
    workspace.mkdir(parents=True, exist_ok=False)
    directory = workspace / "inputs"
    directory.mkdir()
    cohort, inputs, variants = raw_inputs(model, directory, identity)
    subprocess.run([sys.executable, str(release / "scoring/prepare_linear.py"), "--cohort", str(cohort),
                    "--output-dir", str(workspace / "linear")], check=True)
    model.update(cohort=identity(cohort), inputs=inputs, infer_variants=variants,
                 linear={"artifact": identity(workspace / "linear/linear_delta.npz"),
                         "receipt": identity(workspace / "linear/linear_delta.receipt.json")})
    # The historical driver verifies the same schemas, roles, and 100-epoch fit implementation.
    model["runtime"].update(output_dir=str(workspace / "preflight"), fit_ids=FIT_IDS)
    preflight = write(workspace / "prepared_config.json", model)
    subprocess.run([sys.executable, model["programs"]["driver"]["path"], "check", "--config", str(preflight)], check=True)
    preflight.rename(workspace / "base_config.json")


def fit(workspace, worker, gpu, fit_ids):
    config = read(workspace / "base_config.json")
    config["runtime"].update(output_dir=str(workspace / worker), gpu_index=str(gpu),
                             fit_ids=[name for name in FIT_IDS if name in fit_ids])
    path = write(workspace / f"{worker}.json", config)
    env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE="0")
    subprocess.run([sys.executable, config["programs"]["launcher"]["path"], "--config", str(path)],
                   env=env, check=True)


def gather(workspace):
    """Assemble only fresh, complete fits for the notebook scoring cells."""
    found = {}
    for receipt in workspace.glob("*/*/latent_inputs.receipt.json"):
        document = read(receipt)
        fit_id = document["fit_id"]
        if document["status"] != "verified" or fit_id in found:
            raise ValueError(f"Invalid or duplicate fresh Fig. 5J fit {fit_id}.")
        if document["execution"]["fit_epochs"] != 100:
            raise ValueError(f"Fit {fit_id} did not finish 100 epochs.")
        found[fit_id] = receipt.parent
    if set(found) != set(FIT_IDS):
        raise ValueError(f"Incomplete Fig. 5J fits: {sorted(set(FIT_IDS) - found.keys())}")
    out = workspace / "scoring_inputs"
    out.mkdir(exist_ok=False)
    for name, directory in found.items():
        (out / name).symlink_to(directory, target_is_directory=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("template", type=Path)
    prep.add_argument("workspace", type=Path)
    run = sub.add_parser("fit")
    run.add_argument("workspace", type=Path)
    run.add_argument("worker")
    run.add_argument("gpu", type=int, choices=[0, 1])
    run.add_argument("fit_ids", nargs="+", choices=FIT_IDS)
    collect = sub.add_parser("gather")
    collect.add_argument("workspace", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.template.resolve(), args.workspace.resolve())
    elif args.phase == "fit":
        fit(args.workspace.resolve(), args.worker, args.gpu, args.fit_ids)
    else:
        print(gather(args.workspace.resolve()))


if __name__ == "__main__":
    main()
