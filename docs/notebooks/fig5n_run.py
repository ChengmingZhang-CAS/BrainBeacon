"""Run the preserved Fig. 5N training code against a newly prepared split."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ALPHAS = {"alpha_0": 0.0, "alpha_0p1": 0.1, "alpha_0p25": 0.25,
          "alpha_0p5": 0.5, "alpha_0p75": 0.75, "alpha_1": 1.0}
ARMS = [*ALPHAS, "abl7"]
PROGRAMS = ("native_decoder.py", "native_source_zinb.py", "self_only_attention.py",
            "stage1_osm_dev.py", "test_fit100.py", "audit_adapt.py", "stage2.py",
            "fit.py", "objective.py", "verify_selection.py", "protocol.json")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"The archived worker differs at {old[:90]}")
    return code.replace(old, new, 1)


def write_worker(dst, code):
    compile(code, str(dst), "exec")
    with dst.open("x", encoding="utf-8") as handle:
        handle.write(code)


def prepare_workers(workspace, archive, outside_stage1, target_stage1):
    for name in PROGRAMS:
        with (workspace / name).open("xb") as handle:
            handle.write((archive / name).read_bytes())
    manifest = workspace / "inputs/manifest.json"
    code = (archive / "common.py").read_text()
    code = replace_once(code, "INPUT=ROOT/'inputs'", "INPUT=Path(__file__).resolve().parent/'inputs'")
    code = replace_once(
        code, "INPUT_MANIFEST_SHA='bcca6b176f9cc5844e8f8a0c791aec30274b36fbc173ba44ab6532163bbd5ed8'",
        f"INPUT_MANIFEST_SHA={sha(manifest)!r}",
    )
    write_worker(workspace / "common.py", code)

    code = (archive / "fit100.py").read_text()
    old = "oldroot=c.W/'run_within_slice_roi_306090/native/attempt_80885e905fb249c4975eca6b48197b2f'"
    write_worker(workspace / "fit100.py", replace_once(code, old, "oldroot=root"))
    write_worker(workspace / "outside_stage1.py", outside_stage1.read_text())
    write(workspace / "ADAPTATION_IMPLEMENTATION_SEAL.json",
          {"files_sha256": {"fit100.py": sha(workspace / "fit100.py")}})

    code = target_stage1.read_text()
    lines = code.splitlines(keepends=True)
    selection_line = next(line for line in lines if "lock=json.loads" in line)
    code = replace_once(code, selection_line,
        "   lock=json.loads((root/'OVERALL_SELECTION.json').read_text());"
        "chosen=lock['overall_chosen'];"
        "need(lock['status']=='SEALED_SINGLE_OUTSIDE_DEV_SELECTION_BEFORE_TARGET_PREDICTION' "
        "and sha(Path(chosen['checkpoint']))==chosen['checkpoint_sha256'],'fresh selection lock')\n")
    subset = next(line for line in lines if "o=backed[indices,:].to_memory()" in line)
    code = replace_once(code, subset,
        "   indices=np.sort(np.asarray(indices));"
        "need(np.array_equal(indices,fresh['global_indices']),'BSA-only target rows');"
        "o=ad.AnnData(X=fresh['counts'].copy(),obs=backed.obs.iloc[indices].copy(),var=backed.var.copy());"
        "o.obsm['spatial']=fresh['coordinates'].copy();"
        "need(np.array_equal(o.obs_names.astype(str),s['cell_ids'][indices]),'subset ids')\n")
    code = replace_once(code, "  backed=ad.read_h5ad(RAW,backed='r')",
        "  with np.load(root/'target_input/inference_input.npz',allow_pickle=False) as z:"
        "fresh={k:z[k] for k in z.files}\n"
        "  backed=ad.read_h5ad(RAW,backed='r')")
    code = replace_once(code, "sha(root/'fit'/'selection.json') if mode=='predict' else None",
                        "sha(root/'OVERALL_SELECTION.json') if mode=='predict' else None")
    write_worker(workspace / "target_stage1.py", code)

    code = (archive / "target/predict_retry.py").read_text()
    lines = code.splitlines(keepends=True)
    for variable, new in {
        "TARGET": "TARGET=Path(__file__).resolve().parent/'target_input'\n",
        "INPUT_SHA": f"INPUT_SHA={sha(workspace / 'target_input/inference_input.npz')!r}\n",
        "MASK_SHA": f"MASK_SHA={sha(workspace / 'target_input/bsa_masks.npz')!r}\n",
    }.items():
        old_line = next(line for line in lines if line.startswith(f"{variable}="))
        code = replace_once(code, old_line, new)
    code = code.replace("c.PRIOR/'stage1_predict", "root/'stage1_predict")
    write_worker(workspace / "predict_retry.py", code)
    write_worker(workspace / "verify_retry.py", (archive / "target/verify_retry.py").read_text())


def execute(workspace, name, *arguments, gpu=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":16:8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("NVIDIA_TF32_OVERRIDE", None)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    subprocess.run([sys.executable, "-B", "-u", str(workspace / name), str(workspace), *arguments],
                   env=env, check=True)


def outside(workspace, gpu, frozen_model):
    execute(workspace, "test_fit100.py")
    execute(workspace, "outside_stage1.py", gpu=gpu)
    execute(workspace, "stage1_osm_dev.py", gpu=gpu)
    source = frozen_model / "execution/source"
    manifest = frozen_model / "execution/frozen_source_manifest.json"
    checks = read(manifest)["source_tree_sha256"]
    stats = {}
    for name, digest in checks.items():
        p = source / name
        if sha(p) != digest:
            raise ValueError(f"Frozen model source differs at {name}.")
        s = p.stat()
        stats[name] = [s.st_size, s.st_mtime_ns]
    write(workspace / "SOURCE_SEAL.json", {
        "status": "PASS_SHARED_SOURCE_AND_INPUT_PREFLIGHT",
        "source_manifest_sha256": sha(manifest), "source_stat": stats,
        "input_manifest_sha256": sha(workspace / "inputs/manifest.json"),
    })


def fit_arm(workspace, gpu, arm):
    execute(workspace, "fit100.py", arm, gpu=gpu)
    execute(workspace, "audit_adapt.py", arm)
    execute(workspace, "stage2.py", arm, gpu=gpu)
    execute(workspace, "fit.py", arm, "cpu")
    execute(workspace, "verify_selection.py", arm)


def select(workspace):
    candidates, receipts = [], {}
    for arm, alpha in ALPHAS.items():
        selection = workspace / arm / "selection_receipt.json"
        verification = read(workspace / arm / "fit_verification.json")
        result = read(selection)
        if (
            result["status"] != "PASS_OUTSIDE_DEV_SELECTION" or result["target_roi_osm_read"]
            or verification["status"] != "PASS_INDEPENDENT_OUTSIDE_DEV_REPLAY"
            or verification["selection_receipt_sha256"] != sha(selection)
            or len(result["candidates"]) != 4
        ):
            raise ValueError(f"Incomplete outside-development results for {arm}.")
        receipts[arm] = sha(selection)
        candidates.extend({"arm": arm, "alpha": alpha, **item} for item in result["candidates"])
    chosen = min(candidates, key=lambda row: (row["dev_score"], row["alpha"], row["beta"], row["step"]))
    write(workspace / "OVERALL_SELECTION.json", {
        "status": "SEALED_SINGLE_OUTSIDE_DEV_SELECTION_BEFORE_TARGET_PREDICTION",
        "target_roi_osm_read": False, "overall_chosen": chosen, "selection_receipts_sha256": receipts,
        "candidates": candidates,
    })
    print("TARGET MODEL FROM OUTSIDE-DEVELOPMENT SELECTION", json.dumps(chosen), flush=True)


def predict(workspace, gpu, design):
    overall = workspace / "OVERALL_SELECTION.json"
    selected = read(overall)
    arm = selected["overall_chosen"]["arm"]
    with np.load(design, allow_pickle=False) as a:
        axes = {key: a[key] for key in ("cell_ids", "gene_ids", "control_indices")}
    with (workspace / "split.npz").open("xb") as handle:
        np.savez_compressed(handle, **axes)
    with np.load(workspace / "target_input/bsa_masks.npz", allow_pickle=False) as data:
        masks = {key: data[key] for key in ("fraction_pct", "mask_seed", "edit_value")}
        for group in ("direct_mask", "neighbor_mask"):
            masks[group] = np.zeros((30, len(axes["cell_ids"])), dtype=bool)
            masks[group][:, axes["control_indices"]] = data[group]
    with (workspace / "masks.npz").open("xb") as handle:
        np.savez_compressed(handle, cell_ids=axes["cell_ids"], gene_ids=axes["gene_ids"], **masks)
    write(workspace / "PRE_EXECUTION_SEAL.json", {
        "status": "SEALED", "mask_sha256": sha(workspace / "masks.npz"),
        "files_sha256": {f: sha(workspace / f) for f in ("split.npz", "target_input/inference_input.npz")},
    })
    execute(workspace, "target_stage1.py", "predict", gpu=gpu)
    target = workspace / "target"
    target.mkdir()
    names = ("predict_retry.py", "verify_retry.py")
    for name in names:
        shutil.copyfile(workspace / name, target / name)
    # Execute the isolated worker with the fresh common module and inputs.
    write(target / "IMPLEMENTATION_SEAL.json", {
        "status": "SEALED_TARGET_RETRY_BEFORE_PREDICTION", "parent_attempt": str(workspace),
        "input_manifest_sha256": sha(workspace / "inputs/manifest.json"),
        "overall_selection_sha256": sha(overall),
        "selection_receipts_sha256": selected["selection_receipts_sha256"],
        "files_sha256": {name: sha(target / name) for name in names},
    })
    execute(workspace, "predict_retry.py", arm, str(target), gpu=gpu)
    execute(workspace, "verify_retry.py", arm, str(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    functions = {"install": prepare_workers, "outside": outside, "fit": fit_arm, "select": select, "predict": predict}
    options = {
        "install": {"archive": Path, "outside_stage1": Path, "target_stage1": Path},
        "outside": {"gpu": int, "frozen_model": Path}, "fit": {"gpu": int, "arm": str},
        "select": {}, "predict": {"gpu": int, "design": Path},
    }
    for phase, extra in options.items():
        command = sub.add_parser(phase)
        command.add_argument("workspace", type=Path)
        for name, kind in extra.items():
            command.add_argument(name, type=kind)
    args = vars(parser.parse_args())
    command = args.pop("phase")
    args["workspace"] = args["workspace"].resolve(strict=True)
    functions[command](**args)


if __name__ == "__main__":
    main()
