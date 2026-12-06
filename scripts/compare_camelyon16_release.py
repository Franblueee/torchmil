"""Compare binary models with v1.0.2 on real CAMELYON16 CONCH-v1.5 bags.

Run from the repository with its torchmil Python environment:
    python scripts/compare_camelyon16_release.py
Reports and process logs are kept in ignored output/release_comparison/.
One launch is tracked in running_experiments/, independently of this agent.
This is a numerical compatibility check, not an accuracy benchmark.
"""

import argparse
import gc
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tarfile
import tempfile
import traceback

from experiment_status import ExperimentStatus, atomic_write

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "ABMIL", "SmABMIL", "TransformerABMIL", "SmTransformerABMIL",
    "ProbSmoothABMIL", "SmoothABMIL", "TransformerProbSmoothABMIL", "CLAM_SB",
    "DSMIL", "DTFDMIL", "PatchGCN", "DeepGraphSurv", "TransMIL", "CAMIL",
    "IIBMIL", "SETMIL", "GTP", "VAEABMIL",
)
SEEDS = (7, 42)
SAMPLES = {"n_samples_train": 8, "n_samples_test": 16}


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def call(method, inputs, **extra):
    names = inspect.signature(method).parameters
    return method(**{k: v for k, v in inputs.items() if k in names}, **extra)


def snapshot(value):
    import torch
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.is_sparse:
            value = value.to_dense()
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite tensor encountered")
        return value.clone()
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(snapshot(v) for v in value)
    return value


def load_inputs(manifest, slide, name):
    import torch
    from torchmil.datasets import TridentWSIDataset
    dataset = TridentWSIDataset(
        base_path=manifest["processing_dir"], labels_path=manifest["labels_csv"],
        feature_extractor="conch_v15", wsi_names=[slide["name"]],
        bag_keys=["X", "Y", "coords"], wsi_name_col="WSI", wsi_label_col="labels",
        load_at_init=False, dist_thr=3.0,
    )
    bag = dataset[0]
    features, coords = bag["X"], bag["coords"]
    if name == "SETMIL":
        indices = torch.tensor(slide["setmil_indices"])
        features, coords = features[indices], coords[indices]
        coords = coords - coords.min(dim=0).values
    # Build the same normalized spatial graph used by ProcessedMILDataset.
    graph, _, normalized = dataset._build_adj({"coords": coords.numpy()})
    adj = torch.sparse_coo_tensor(graph, normalized, (len(features), len(features)))
    return {
        "X": features.unsqueeze(0).clone().requires_grad_(True),
        "Y": bag["Y"].reshape(1), "coords": coords.unsqueeze(0),
        "mask": torch.ones(1, len(features), dtype=torch.bool),
        "adj": adj.to_dense().float().unsqueeze(0),
    }


def make_model(name, width, variant):
    import torchmil.models as models
    from torchmil.nn import VariationalAutoEncoderMIL
    cls = getattr(models, name)
    signature = inspect.signature(cls).parameters
    kwargs = {k: v for k, v in SAMPLES.items() if k in signature}
    kwargs["in_shape"] = (width,)
    if name == "CAMIL":
        kwargs["n_landmarks"] = 64
    if variant != "release":
        if variant != "default":
            kwargs["n_outputs"] = 1
        if variant == "clam_legacy_objective":
            kwargs["subtyping"] = True
    if name == "VAEABMIL":
        kwargs["feat_ext"] = VariationalAutoEncoderMIL(input_shape=(width,))
    return cls(**kwargs)


def capture(name, inputs, seed, variant):
    import torch
    seed_all(seed)
    model = make_model(name, inputs["X"].shape[-1], variant)
    result = {"inputs": snapshot(inputs)}
    model.eval()
    # GTP's relevance-based instance predictions call autograd even in eval mode.
    with torch.set_grad_enabled(name == "GTP"):
        seed_all(seed + 100)
        result["eval_forward"] = snapshot(call(model.forward, inputs))
        result["initial_state"] = snapshot(model.state_dict())
        seed_all(seed + 101)
        result["eval_predict"] = snapshot(call(model.predict, inputs, return_inst_pred=False))
        seed_all(seed + 102)
        result["instance_predictions"] = snapshot(call(model.predict, inputs, return_inst_pred=True))
        if "return_att" in inspect.signature(model.forward).parameters:
            seed_all(seed + 103)
            result["attention"] = snapshot(call(model.forward, inputs, return_att=True))
    model.train()
    inputs["X"].grad = None
    seed_all(seed + 200)
    prediction, losses = call(model.compute_loss, inputs)
    if variant == "clam_legacy_objective":
        # Diagnostic only: reconstruct v1.0.2's two-class sum. B=1 throughout.
        losses["InstLoss"] = losses["InstLoss"] * 2
    result["train_prediction"] = snapshot(prediction)
    result["losses"] = snapshot(losses)
    total = sum(losses.values()).sum()
    result["total_loss"] = snapshot(total)
    if name == "CLAM_SB":
        bag_loss = losses[model.criterion.__class__.__name__].sum()
        parameters = dict(model.named_parameters())
        gradients = torch.autograd.grad(bag_loss, tuple(parameters.values()),
                                        retain_graph=True, allow_unused=True)
        result["bag_loss_gradients"] = snapshot(dict(zip(parameters, gradients)))
    total.backward()
    result["parameter_gradients"] = snapshot({k: p.grad for k, p in model.named_parameters()})
    result["input_gradient"] = snapshot(inputs["X"].grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.step()
    result["updated_state"] = snapshot(model.state_dict())
    result["optimizer_state"] = snapshot(optimizer.state_dict())
    model.eval()
    with torch.set_grad_enabled(name == "GTP"):
        seed_all(seed + 300)
        result["output_after_step"] = snapshot(call(model.forward, inputs))
        seed_all(seed + 301)
        result["predict_after_step"] = snapshot(call(model.predict, inputs))
        # Reconstruct the model and check strict checkpoint loading and outputs.
        checkpoint = io.BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = make_model(name, inputs["X"].shape[-1], variant)
        restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
        restored.eval()
        seed_all(seed + 300)
        result["checkpoint_output"] = snapshot(call(restored.forward, inputs))
        if not torch.equal(result["checkpoint_output"], result["output_after_step"]):
            raise AssertionError("Checkpoint roundtrip changed predictions")
        if name == "IIBMIL":
            seed_all(seed + 400)
            model.update_prototypes(inputs["X"], inputs["mask"])
            result["updated_prototypes"] = snapshot(model.prototypes)
    return result


def worker(args):
    sys.path.insert(0, str(args.package_root))
    import torch
    import torchmil
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads(args.manifest.read_text())
    print(f"Import: {torchmil.__file__}", flush=True)
    variants = ["release"] if args.implementation == "release" else ["default", "explicit_binary"]
    if args.implementation == "current" and args.model == "CLAM_SB":
        variants.append("clam_legacy_objective")
    for slide in manifest["slides"]:
        for seed in SEEDS:
            for variant in variants:
                inputs = load_inputs(manifest, slide, args.model)
                result = capture(args.model, inputs, seed, variant)
                filename = f"{slide['name']}-{seed}-{variant}.pt"
                torch.save(result, args.snapshots / filename)
                print(f"Completed {args.model} {filename}", flush=True)
                del result, inputs
                gc.collect()


def compare(actual, expected):
    import torch
    stats = {"exact": True, "tensors": 0, "elements": 0, "max_abs_difference": 0.0,
             "max_relative_difference": 0.0, "mismatched_tensors": 0, "examples": []}
    def fail(path):
        stats["exact"] = False
        if len(stats["examples"]) < 5:
            stats["examples"].append(path)
    def walk(a, b, path):
        if isinstance(b, torch.Tensor):
            stats["tensors"] += 1
            stats["elements"] += b.numel()
            if not isinstance(a, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
                fail(path + ": shape/dtype")
                return
            if not torch.equal(a, b):
                stats["mismatched_tensors"] += 1
                fail(path)
                if a.numel():
                    difference = (a.double() - b.double()).abs()
                    stats["max_abs_difference"] = max(stats["max_abs_difference"], difference.max().item())
                    relative = difference / b.double().abs().clamp_min(1e-12)
                    stats["max_relative_difference"] = max(stats["max_relative_difference"], relative.max().item())
        elif isinstance(b, dict):
            if not isinstance(a, dict) or a.keys() != b.keys():
                fail(path + ": keys")
                return
            for key in b:
                walk(a[key], b[key], path + "/" + str(key))
        elif isinstance(b, (tuple, list)):
            if not isinstance(a, (tuple, list)) or len(a) != len(b):
                fail(path + ": sequence length")
                return
            for i, value in enumerate(b):
                walk(a[i], value, f"{path}/{i}")
        elif a != b:
            fail(path + ": value/None")
    walk(actual, expected, "")
    return stats


def prepare_manifest(data_root):
    import csv
    import h5py
    import numpy as np
    processing = data_root / "20x_512px_0px_overlap"
    labels = {row["WSI"]: int(row["labels"]) for row in csv.DictReader((data_root / "splits.csv").open())}
    slides = []
    # Smallest complete bags of each class, selected after inspecting all 398 file headers.
    for name in ("normal_042", "tumor_059"):
        feature_file = processing / "features_conch_v15" / f"{name}.h5"
        coordinate_file = processing / "patches" / f"{name}_patches.h5"
        with h5py.File(feature_file) as file:
            features = file["features"][:]
        with h5py.File(coordinate_file) as file:
            pixel_coords = file["coords"][:]
        coords = (pixel_coords / 512).astype(int)
        candidates = []
        for point in coords:
            origin = point - 8
            indices = np.flatnonzero(((coords >= origin) & (coords < origin + 16)).all(axis=1))
            candidates.append(indices)
        selected = max(candidates, key=len)
        slides.append(dict(name=name, label=labels[name], patches=len(features), width=features.shape[1],
                           feature_file=str(feature_file), coordinate_file=str(coordinate_file),
                           feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                           coordinate_sha256=hashlib.sha256(pixel_coords.tobytes()).hexdigest(),
                           setmil_indices=selected.tolist(), setmil_patches=len(selected)))
    return dict(data_root=str(data_root), processing_dir=str(processing) + "/",
                labels_csv=str(data_root / "splits.csv"), slides=slides, seeds=list(SEEDS),
                device="cpu", deterministic=True, threads=1, batch_size=1,
                configuration="Default model dimensions; CAMIL n_landmarks=64 (default None is unusable); MC attention samples 8 train/16 eval; default VAE(768 -> 128 -> 64). Spatial graph dist_thr=3.0 and normalized float32 weights.",
                graph_distance_threshold=3.0,
                setmil="Densest deterministic 16x16 spatial crop; translate crop origin to zero. Other models use complete bags.",
                sample_overrides=SAMPLES)


def run_worker(command, log_path):
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=900)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        if code:
            raise RuntimeError(f"Worker exited {code}; see {log_path}")


def write_report(report, directory):
    atomic_write(directory / "report.json", json.dumps(report, indent=2))
    lines = ["# CAMELYON16 binary release comparison", "",
             f"Release: {report['release']} ({report['release_commit']}); current: {report['current_commit']}.", "",
             "Real CONCH-v1.5 features; two seeds, negative and positive bags, B=1, CPU float32.",
             report.get("manifest", {}).get("configuration", ""),
             report.get("manifest", {}).get("setmil", ""), "",
             "Exact means torch.equal, including dtype, shape, state keys and None gradients.", "",
             "| Model | Cases | Forward | Losses | Parameter gradients | Input gradients | Adam update | Checkpoint | Result |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    for name, result in report["models"].items():
        cases = result.get("cases", [])
        def outcome(keys):
            if not cases:
                return "Error"
            return "Exact" if all(case["checks"][key]["exact"] for case in cases for key in keys) else "Different"
        stages = [("eval_forward", "train_prediction", "eval_predict", "instance_predictions"),
                  ("losses", "total_loss"), ("parameter_gradients",), ("input_gradient",),
                  ("updated_state", "optimizer_state", "output_after_step", "predict_after_step"),
                  ("checkpoint_output",)]
        lines.append(f"| {name} | {len(cases)} | " + " | ".join(outcome(keys) for keys in stages)
                     + f" | {result['status']} |")
    lines += ["", "## Evaluation logits and training losses (default binary constructor)", "",
              "| Model | Slide | Seed | Release logit | Current logit | Release losses | Current losses |",
              "| --- | --- | ---: | --- | --- | --- | --- |"]
    for name, result in report["models"].items():
        for case in result.get("cases", []):
            if case["variant"] == "default":
                lines.append(f"| {name} | {case['slide']} | {case['seed']} | {case['release_output']} | "
                             f"{case['current_output']} | {case['release_losses']} | {case['current_losses']} |")
    lines += ["", "Per-stage differences, output/loss values, configuration, file hashes, and logs: report.json.",
              "CLAM legacy-objective diagnostics reconstruct the former class sum without modifying model code.",
              "This checks numerical compatibility on selected bags, not accuracy or exhaustive configuration equivalence.", ""]
    atomic_write(directory / "report.md", "\n".join(lines))


def main(args):
    import torch
    torch.set_num_threads(1)
    tracker = ExperimentStatus(ROOT)
    launch = tracker.create("camelyon16-release-comparison", args.models,
                            f"{len(args.models)} models; 2 slides; 2 seeds; default and explicit binary; real CONCH-v1.5",
                            "Results: output/release_comparison/" )
    directory = ROOT / "output" / "release_comparison" / launch
    directory.mkdir(parents=True)
    report = dict(launch=launch, release=args.release,
                  release_commit=subprocess.check_output(["git", "rev-parse", args.release], cwd=ROOT, text=True).strip(),
                  current_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  torch_version=torch.__version__, python=sys.version, models={})
    interrupted = False
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        report["manifest"] = manifest = prepare_manifest(args.data_root)
        manifest_path = directory / "manifest.json"
        atomic_write(manifest_path, json.dumps(manifest, indent=2))
        write_report(report, directory)
        with tempfile.TemporaryDirectory(prefix="torchmil-release-") as temporary:
            release_root = Path(temporary)
            archive = subprocess.check_output(["git", "archive", args.release, "torchmil"], cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(archive)) as files:
                files.extractall(release_root, filter="data")
            for name in args.models:
                tracker.task(launch, name, "Running", pid=os.getpid())
                print(f"Comparing {name}", flush=True)
                try:
                    with tempfile.TemporaryDirectory(prefix=f"{name}-snapshots-") as snapshots:
                        for implementation, package_root in (("release", release_root), ("current", ROOT)):
                            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--model", name,
                                       "--implementation", implementation, "--package-root", str(package_root),
                                       "--manifest", str(manifest_path), "--snapshots", snapshots]
                            run_worker(command, directory / f"{name}-{implementation}.log")
                        result = {"status": "Exact", "cases": [], "logs": [f"{name}-release.log", f"{name}-current.log"]}
                        for slide in manifest["slides"]:
                            for seed in SEEDS:
                                prefix = f"{slide['name']}-{seed}-"
                                reference = torch.load(Path(snapshots) / (prefix + "release.pt"), weights_only=True)
                                for variant in ("default", "explicit_binary"):
                                    current = torch.load(Path(snapshots) / (prefix + variant + ".pt"), weights_only=True)
                                    checks = {key: compare(current[key], value) for key, value in reference.items()}
                                    case = dict(slide=slide["name"], seed=seed, variant=variant, checks=checks,
                                                release_output=reference["eval_forward"].tolist(),
                                                current_output=current["eval_forward"].tolist(),
                                                release_losses={k: v.tolist() for k, v in reference["losses"].items()},
                                                current_losses={k: v.tolist() for k, v in current["losses"].items()})
                                    result["cases"].append(case)
                                    if not all(check["exact"] for check in checks.values()):
                                        result["status"] = "Different"
                                    del current
                                if name == "CLAM_SB":
                                    legacy = torch.load(Path(snapshots) / (prefix + "clam_legacy_objective.pt"), weights_only=True)
                                    result.setdefault("legacy_objective_diagnostics", []).append(
                                        dict(slide=slide["name"], seed=seed,
                                             checks={key: compare(legacy[key], value) for key, value in reference.items()}))
                                    del legacy
                                del reference
                                gc.collect()
                    report["models"][name] = result
                    tracker.task(launch, name, "Completed" if result["status"] == "Exact" else "Failed",
                                 note=f"{result['status']}; {directory}/report.json")
                    print(f"  {name}: {result['status']}", flush=True)
                except Exception as error:
                    report["models"][name] = dict(status="Error", error=str(error), traceback=traceback.format_exc())
                    tracker.task(launch, name, "Failed", note=str(error))
                    print(f"  {name}: ERROR {error}", flush=True)
                write_report(report, directory)
    except BaseException:
        interrupted = True
        raise
    finally:
        write_report(report, directory)
        tracker.finish(launch, interrupted=interrupted, note=f"Report: {directory}/report.md; process logs: {directory}")
        print(f"Report: {directory}/report.md", flush=True)
    return int(any(result["status"] != "Exact" for result in report["models"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/data_fjaviersaezm/CAMELYON16/trident"))
    parser.add_argument("--release", default="v1.0.2")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                        help="Optionally rerun only selected models")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--implementation", choices=("current", "release"), help=argparse.SUPPRESS)
    parser.add_argument("--package-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--snapshots", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        raise SystemExit(main(args))
