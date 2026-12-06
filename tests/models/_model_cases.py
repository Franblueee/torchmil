"""Small deterministic model cases for multiclass tests."""

import inspect
import random

import numpy as np
import torch


MODEL_NAMES = (
    "ABMIL",
    "SmABMIL",
    "TransformerABMIL",
    "SmTransformerABMIL",
    "ProbSmoothABMIL",
    "SmoothABMIL",
    "TransformerProbSmoothABMIL",
    "CLAM_SB",
    "DSMIL",
    "DTFDMIL",
    "PatchGCN",
    "DeepGraphSurv",
    "TransMIL",
    "CAMIL",
    "IIBMIL",
    "SETMIL",
    "GTP",
    "VAEABMIL",
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_case(name, seed=42, batch_size=3, n_outputs=None):
    import torchmil.models as models
    from torchmil.nn import VariationalAutoEncoderMIL

    seed_all(seed)
    mask = torch.ones(batch_size, 16, dtype=torch.bool)
    mask[0, -2:] = False
    inputs = {
        "X": torch.randn(batch_size, 16, 16),
        "Y": torch.arange(batch_size)
        % (n_outputs if n_outputs and n_outputs > 1 else 2),
        "mask": mask,
        "adj": torch.eye(16).expand(batch_size, -1, -1).clone(),
        "coords": torch.cartesian_prod(torch.arange(4), torch.arange(4))
        .float()
        .expand(batch_size, -1, -1),
    }
    cls = getattr(models, name)
    options = {
        "att_dim": 16,
        "hidden_dim": 16,
        "nystrom_att_dim": 16,
        "transf_att_dim": 16,
        "n_landmarks": 4,
        "n_clusters": 4,
        "n_groups": 4,
        "n_samples_train": 3,
        "n_samples_test": 3,
        "k_sample": 2,
    }
    kwargs = {
        k: v for k, v in options.items() if k in inspect.signature(cls).parameters
    }
    kwargs["in_shape"] = (16,)
    if n_outputs is not None:
        kwargs["n_outputs"] = n_outputs
    seed_all(seed + 1000)
    if name == "VAEABMIL":
        kwargs["feat_ext"] = VariationalAutoEncoderMIL(
            input_shape=(16,), layer_sizes=[16, 8], activations=["relu", "None"]
        )
    return cls(**kwargs), inputs


def call_with_inputs(method, inputs, **extra):
    kwargs = {
        k: v for k, v in inputs.items() if k in inspect.signature(method).parameters
    }
    return method(**kwargs, **extra)
