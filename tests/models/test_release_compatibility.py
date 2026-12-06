"""Exact binary compatibility with the source published as torchmil v1.0.2.

Run with: python -m pytest -q tests/models/test_release_compatibility.py
The release is read from the local Git tag; no checkout or download is needed.
Uses small generated fixtures, independently seeded in isolated release/current
processes, without external datasets or network access. Checks parameter and input
gradients, Adam state, instance predictions, checkpoint roundtrips and prototypes.
CLAM's instance objective intentionally follows the official implementation now;
its inference and bag-classification objective retain exact compatibility.
"""

import io
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import torch

from _model_cases import MODEL_NAMES, binary_snapshot


CASES = [(7, 1), (42, 3), (123, 3)]


@pytest.fixture(scope="module")
def release_results(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    tag = "v1.0.2"
    ref = subprocess.run(
        ["git", "rev-parse", "--verify", f"{tag}^{{commit}}"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if ref.returncode:
        pytest.skip(f"Local release tag {tag} is needed for the comparison")
    archive = subprocess.check_output(["git", "archive", tag, "torchmil"], cwd=root)
    release_dir = tmp_path_factory.mktemp("torchmil-release")
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        files.extractall(release_dir, **options)
    output = release_dir / "snapshots.pt"
    worker = """
import sys
import torch
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from _model_cases import MODEL_NAMES, binary_snapshot
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
results = {}
for name in MODEL_NAMES:
    for seed, batch_size in [(7, 1), (42, 3), (123, 3)]:
        results[(name, seed, batch_size)] = binary_snapshot(name, seed, batch_size)
torch.save(results, sys.argv[3])
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            worker,
            str(release_dir),
            str(Path(__file__).parent),
            str(output),
        ],
        cwd=release_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return torch.load(output, weights_only=True)


@pytest.fixture(scope="module", autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


def assert_exact(actual, expected, path=""):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        assert torch.equal(actual, expected), path
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_exact(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, tuple):
        assert len(actual) == len(expected), path
        for index, value in enumerate(expected):
            assert_exact(actual[index], value, f"{path}/{index}")
    else:
        assert actual == expected, path


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("seed,batch_size", CASES)
@pytest.mark.parametrize("n_outputs", [None, 1], ids=["default", "explicit-binary"])
def test_binary_matches_release(release_results, name, seed, batch_size, n_outputs):
    actual = binary_snapshot(name, seed, batch_size, n_outputs)
    expected = release_results[(name, seed, batch_size)]
    if name == "CLAM_SB":
        for key in (
            "initial_state", "eval_forward", "attention", "instance_predictions",
            "train_prediction", "bag_loss_gradients", "prediction_after_step",
            "predict_after_step", "checkpoint_prediction",
        ):
            assert_exact(actual[key], expected[key], f"{name}/{key}")
        assert_exact(
            actual["losses"]["BCEWithLogitsLoss"],
            expected["losses"]["BCEWithLogitsLoss"],
            f"{name}/bag_loss",
        )
    else:
        assert_exact(actual, expected, name)
