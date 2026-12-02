import pytest
import torch

from _model_cases import MODEL_NAMES, call_with_inputs, make_case


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("n_outputs", [2, 3])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_multiclass_training_step(name, n_outputs, batch_size):
    model, inputs = make_case(name, batch_size=batch_size, n_outputs=n_outputs)
    assert isinstance(model.criterion, torch.nn.CrossEntropyLoss)
    prediction, losses = call_with_inputs(model.compute_loss, inputs)
    assert prediction.shape == (batch_size, n_outputs)
    assert torch.isfinite(prediction).all()
    assert all(loss.ndim == 0 and torch.isfinite(loss) for loss in losses.values())
    sum(losses.values()).backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    model.eval()
    prediction = call_with_inputs(model.forward, inputs)
    assert prediction.shape == (batch_size, n_outputs)
    assert torch.isfinite(prediction).all()
    prediction = call_with_inputs(model.predict, inputs, return_inst_pred=False)
    assert prediction.shape == (batch_size, n_outputs)
    assert torch.isfinite(prediction).all()


@pytest.mark.parametrize("name", ["DSMIL", "DTFDMIL", "IIBMIL"])
def test_multiclass_instance_predictions(name):
    model, inputs = make_case(name, n_outputs=3)
    prediction, instances = call_with_inputs(
        model.predict, inputs, return_inst_pred=True
    )
    assert prediction.shape == (3, 3)
    assert instances.shape == (3, 16, 3)


@pytest.mark.parametrize("mode", ["maxmin", "max", "afs"])
def test_dtfdmil_multiclass_distillation_without_mask(mode):
    model, inputs = make_case("DTFDMIL", n_outputs=3)
    model.distill_mode = mode
    inputs.pop("mask")
    prediction, pseudo = call_with_inputs(
        model.forward, inputs, return_pseudo_pred=True
    )
    assert prediction.shape == (3, 3)
    assert pseudo.shape == (3, 4, 3)
    _, losses = call_with_inputs(model.compute_loss, inputs)
    sum(losses.values()).backward()


def test_iibmil_multiclass_prototypes():
    model, inputs = make_case("IIBMIL", n_outputs=3)
    with torch.no_grad():
        model.update_prototypes(inputs["X"], inputs["mask"])
    assert model.prototypes.shape == (3, 16)
    assert torch.isfinite(model.prototypes).all()
    assert (model.prototypes.abs().sum(dim=1) > 0).all()
    _, losses = call_with_inputs(model.compute_loss, inputs)
    sum(losses.values()).backward()
