import torch
import pytest

from torchmil.models import CLAM_SB


@pytest.fixture
def batch_size():
    return 2


@pytest.fixture
def bag_size():
    return 5


@pytest.fixture
def in_shape():
    return (10,)


@pytest.fixture
def features(batch_size, bag_size, in_shape):
    return torch.randn(batch_size, bag_size, *in_shape)


@pytest.fixture
def mask(batch_size, bag_size):
    return torch.randint(0, 2, (batch_size, bag_size), dtype=torch.bool)


@pytest.fixture
def labels(batch_size):
    return torch.randint(0, 2, (batch_size,))


def test_clam_sb_forward(features, mask):
    model = CLAM_SB(in_shape=(10,))
    Y_pred = model(features, mask)
    assert Y_pred.shape == (features.shape[0],)


def test_clam_sb_forward_return_att(features, mask):
    model = CLAM_SB(in_shape=(10,))
    Y_pred, att = model(features, mask, return_att=True)
    assert Y_pred.shape == (features.shape[0],)
    assert att.shape == (features.shape[0], features.shape[1])


def test_clam_sb_forward_return_emb(features, mask):
    model = CLAM_SB(in_shape=(10,))
    Y_pred, emb = model(features, mask, return_emb=True)
    assert Y_pred.shape == (features.shape[0],)
    assert emb.shape == features.shape


def test_clam_sb_compute_loss(features, mask, labels):
    model = CLAM_SB(in_shape=(10,))
    Y_pred, loss_dict = model.compute_loss(labels, features, mask)
    assert Y_pred.shape == (features.shape[0],)
    assert "BCEWithLogitsLoss" in loss_dict
    assert "InstLoss" in loss_dict


def test_clam_sb_predict(features, mask):
    model = CLAM_SB(in_shape=(10,))
    Y_pred, y_inst_pred = model.predict(features, mask)
    assert Y_pred.shape == (features.shape[0],)
    assert y_inst_pred.shape == (features.shape[0], features.shape[1])


def test_clam_sb_predict_return_inst_pred_false(features, mask):
    model = CLAM_SB(in_shape=(10,))
    Y_pred = model.predict(features, mask, return_inst_pred=False)
    assert Y_pred.shape == (features.shape[0],)


def test_clam_sb_inst_eval(features):
    model = CLAM_SB(in_shape=(10,))
    att = torch.randn(features.shape[1])
    emb = torch.randn(features.shape[1], 10)
    instance_loss, all_preds, all_targets = model.inst_eval(
        att, emb, model.inst_classifiers[0]
    )
    assert instance_loss.shape == ()
    assert all_preds.shape == (2 * min(model.k_sample, features.shape[1]), 1)
    assert all_targets.shape == (2 * min(model.k_sample, features.shape[1]),)


def test_clam_sb_inst_eval_out(features):
    model = CLAM_SB(in_shape=(10,))
    att = torch.randn(features.shape[1])
    emb = torch.randn(features.shape[1], 10)
    instance_loss, p_preds, p_targets = model.inst_eval_out(
        att, emb, model.inst_classifiers[0]
    )
    assert instance_loss.shape == ()
    assert p_preds.shape == (min(model.k_sample, features.shape[1]), 1)
    assert p_targets.shape == (min(model.k_sample, features.shape[1]),)


def test_clam_sb_compute_inst_loss(features, labels):
    model = CLAM_SB(in_shape=(10,))
    att = torch.randn(features.shape[0], features.shape[1])
    emb = torch.randn(features.shape[0], features.shape[1], 10)
    inst_loss = model.compute_inst_loss(att, emb, labels)
    assert inst_loss.shape == ()


def test_clam_sb_invalid_inst_loss_name():
    with pytest.raises(ValueError):
        CLAM_SB(in_shape=(10,), inst_loss_name="InvalidLoss")


def test_clam_sb_supports_multiclass(features, mask):
    model = CLAM_SB(in_shape=(10,), n_outputs=3)
    assert model.num_outputs == 3
    assert model(features, mask).shape == (2, 3)


@pytest.mark.parametrize("n_outputs", [1, 3])
@pytest.mark.parametrize("subtyping", [False, True])
def test_clam_sb_official_instance_objective(n_outputs, subtyping):
    model = CLAM_SB(in_shape=(10,), n_outputs=n_outputs, subtyping=subtyping)
    att = torch.tensor([[0.1, 0.9, 0.3, 0.7]])
    emb = torch.randn(1, 4, 10)
    mask = torch.tensor([[True, True, True, False]])
    label = torch.tensor([1])

    expected, _, _ = model.inst_eval(
        att[0], emb[0], model.inst_classifiers[1], mask[0]
    )
    if subtyping:
        for class_idx in (0, 2) if n_outputs == 3 else (0,):
            out_loss, _, _ = model.inst_eval_out(
                att[0], emb[0], model.inst_classifiers[class_idx], mask[0]
            )
            expected = expected + out_loss
        expected = expected / len(model.inst_classifiers)

    actual = model.compute_inst_loss(att, emb, label, mask)
    torch.testing.assert_close(actual, expected)
    # Duplicating a bag must not change its weight relative to the bag-level loss.
    duplicated = model.compute_inst_loss(
        att.repeat(2, 1), emb.repeat(2, 1, 1), label.repeat(2), mask.repeat(2, 1)
    )
    torch.testing.assert_close(duplicated, actual)
    actual.backward()
    for class_idx, classifier in enumerate(model.inst_classifiers):
        assert all(
            (parameter.grad is not None) == (subtyping or class_idx == 1)
            for parameter in classifier.parameters()
        )


def test_clam_sb_subtyping_disabled_by_default(monkeypatch):
    model = CLAM_SB(in_shape=(10,), n_outputs=3)
    assert model.subtyping is False

    def unexpected_out_of_class(*args, **kwargs):
        pytest.fail("Out-of-class supervision must be opt-in")

    monkeypatch.setattr(model, "inst_eval_out", unexpected_out_of_class)
    _, losses = model.compute_loss(torch.tensor([2]), torch.randn(1, 5, 10))
    assert torch.isfinite(losses["InstLoss"])
