import torch
import pytest

# Import the modules to be tested
from torchmil.models.iibmil import IIBMIL


# Fixtures for test data
@pytest.fixture
def sample_input_iibmil():
    batch_size = 2
    n_instances = 10
    n_queries = 5
    in_dim = 256
    # X: (batch_size, n_instances, in_dim)
    X = torch.randn(batch_size, n_instances, in_dim)
    # U: (batch_size, n_queries, in_dim)
    U = torch.randn(batch_size, n_queries, in_dim)
    # mask: (batch_size, n_instances)
    mask = torch.randint(0, 2, (batch_size, n_instances)).bool()
    return X, U, mask


@pytest.fixture
def sample_iibmil_data():
    batch_size = 2
    bag_size = 10
    input_shape = (256,)
    # X: (batch_size, bag_size, *input_shape)
    X = torch.randn(batch_size, bag_size, *input_shape)
    # Y: (batch_size,)
    Y = torch.randint(0, 2, (batch_size,)).float()
    # mask: (batch_size, bag_size)
    mask = torch.randint(0, 2, (batch_size, bag_size)).bool()
    return X, Y, mask, input_shape


# Test IIBMIL
def test_iibmil(sample_iibmil_data):
    X, Y, mask, input_shape = sample_iibmil_data
    att_dim = 128
    n_layers_encoder = 1
    n_layers_decoder = 1
    n_heads = 4

    model = IIBMIL(
        in_shape=input_shape,
        att_dim=att_dim,
        n_layers_encoder=n_layers_encoder,
        n_layers_decoder=n_layers_decoder,
        n_heads=n_heads,
    )

    # Test forward pass
    Y_pred = model(X, mask)
    assert Y_pred.shape == (X.shape[0],), "Output shape should be (batch_size,)"

    # Test compute_loss
    Y_pred, loss_dict = model.compute_loss(Y, X, mask)
    assert Y_pred.shape == (X.shape[0],), "Output shape should be (batch_size,)"
    assert isinstance(loss_dict, dict), "Loss should be a dictionary"
    assert (
        "BCEWithLogitsLoss" in loss_dict
    ), "Loss dict should contain the criterion loss"
    assert "InstLoss" in loss_dict, "Loss dict should contain the instance loss"

    # Test predict
    Y_pred, y_inst_pred = model.predict(X, mask, return_inst_pred=True)
    assert Y_pred.shape == (X.shape[0],), "Output shape should be (batch_size,)"
    assert y_inst_pred.shape == (
        X.shape[0],
        X.shape[1],
    ), "Instance prediction shape should be (batch_size, bag_size)"

    Y_pred = model.predict(X, mask, return_inst_pred=False)
    assert Y_pred.shape == (X.shape[0],), "Output shape should be (batch_size,)"


def test_iibmil_supports_multiclass(sample_iibmil_data):
    X, _, mask, input_shape = sample_iibmil_data
    model = IIBMIL(in_shape=input_shape, n_outputs=3)
    assert model.num_outputs == 3
    assert model(X, mask).shape == (2, 3)


@pytest.mark.parametrize("n_outputs", [1, 2, 3])
@pytest.mark.parametrize("masked", [False, True])
def test_prototype_selection_uses_binary_logits_or_multiclass_probabilities(
    monkeypatch, n_outputs, masked
):
    model = IIBMIL(in_shape=(4,), att_dim=4, n_outputs=n_outputs)
    embeddings = torch.arange(44, dtype=torch.float32).reshape(1, 11, 4)
    mask = torch.ones(1, 11, dtype=torch.bool) if masked else None
    if masked:
        mask[0, -1] = False
    if n_outputs == 1:
        logits = torch.arange(11, dtype=torch.float32).reshape(1, 11)
        # Preserve the existing binary high/low-logit prototype ordering.
        expected_indices = [9 if masked else 10, 0]
    else:
        logits = torch.zeros(1, 11, n_outputs)
        # The largest raw logits are uninformative: every class has the same score.
        logits[0, 0, :] = 100
        for class_idx in range(n_outputs):
            logits[0, class_idx + 1, :] = -1
            logits[0, class_idx + 1, class_idx] = 2
        logits[0, -1, :] = -2
        logits[0, -1, 0] = 3
        expected_indices = [1 if masked else 10, *range(2, n_outputs + 1)]

    def forward(*args, **kwargs):
        return torch.zeros(1), logits, embeddings

    monkeypatch.setattr(model, "forward", forward)
    with torch.no_grad():
        # There are 10 or 11 valid instances, so the top 10% selects one per class.
        model.update_prototypes(embeddings, mask, proto_m=0.0)
    torch.testing.assert_close(
        model.prototypes, embeddings[0, expected_indices], rtol=0, atol=0
    )
