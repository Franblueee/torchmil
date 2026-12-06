"""Small deterministic model cases shared by multiclass and release checks."""

import inspect
import io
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


def snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: snapshot(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(snapshot(val) for val in value)
    return value


def binary_snapshot(name, seed, batch_size, n_outputs=None):
    model, inputs = make_case(name, seed, batch_size, n_outputs)
    inputs["X"].requires_grad_(True)
    model.eval()
    seed_all(seed + 2000)
    result = {"eval_forward": snapshot(call_with_inputs(model.forward, inputs))}
    result["initial_state"] = snapshot(model.state_dict())
    seed_all(seed + 2002)
    result["instance_predictions"] = snapshot(
        call_with_inputs(model.predict, inputs, return_inst_pred=True)
    )
    if "return_att" in inspect.signature(model.forward).parameters:
        seed_all(seed + 2001)
        result["attention"] = snapshot(
            call_with_inputs(model.forward, inputs, return_att=True)
        )
    model.train()
    seed_all(seed + 3000)
    prediction, losses = call_with_inputs(model.compute_loss, inputs)
    result["train_prediction"] = snapshot(prediction)
    result["losses"] = snapshot(losses)
    total_loss = sum(losses.values()).sum()
    result["total_loss"] = snapshot(total_loss)
    if name == "CLAM_SB":
        parameters = dict(model.named_parameters())
        bag_loss = losses[model.criterion.__class__.__name__].sum()
        gradients = torch.autograd.grad(
            bag_loss, tuple(parameters.values()), retain_graph=True, allow_unused=True
        )
        result["bag_loss_gradients"] = snapshot(dict(zip(parameters, gradients)))
    total_loss.backward()
    result["gradients"] = {key: snapshot(p.grad) for key, p in model.named_parameters()}
    result["input_gradient"] = snapshot(inputs["X"].grad)
    assert result["input_gradient"] is not None, name
    assert torch.isfinite(result["input_gradient"]).all(), name
    gradients = [gradient for gradient in result["gradients"].values() if gradient is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients), name
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.step()
    result["updated_state"] = snapshot(model.state_dict())
    result["optimizer_state"] = snapshot(optimizer.state_dict())
    model.eval()
    seed_all(seed + 4000)
    result["prediction_after_step"] = snapshot(call_with_inputs(model.forward, inputs))
    seed_all(seed + 4001)
    result["predict_after_step"] = snapshot(call_with_inputs(model.predict, inputs))
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored, _ = make_case(name, seed, batch_size, n_outputs)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    restored.eval()
    seed_all(seed + 4000)
    result["checkpoint_prediction"] = snapshot(call_with_inputs(restored.forward, inputs))
    assert torch.equal(result["checkpoint_prediction"], result["prediction_after_step"]), name
    if name == "IIBMIL":
        seed_all(seed + 5000)
        with torch.no_grad():
            model.update_prototypes(inputs["X"], inputs["mask"])
        result["updated_prototypes"] = snapshot(model.prototypes)
    return result
