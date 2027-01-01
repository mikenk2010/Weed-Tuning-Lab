"""Tuning on a tiny untrained vision model and generated images. No downloads."""
import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Dinov2Config, Dinov2Model

from weedsite.model import (
    Classifier,
    LoRA,
    Settings,
    embed,
    fit_head,
    load_photos,
    prepare,
    trainable,
    tune,
)

SMALL = Settings(steps=40, batch=16, crop=28, rank=2, lora_lr=3e-3, full_lr=1e-3, head_lr=1e-2)


def tiny():
    return Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                    image_size=28, patch_size=14))


def colours(names):
    """Red photos for names starting with r, blue for the rest."""
    out = torch.zeros(len(names), 3, 32, 32, dtype=torch.uint8)
    for i, n in enumerate(names):
        out[i, 0 if n[0] == "r" else 2] = 200
    return out


NAMES, LABELS = ["r"] * 20 + ["b"] * 20, [0] * 20 + [1] * 20


def test_trainable_weights_grow_from_head_to_lora_to_full():
    sizes = [trainable(Classifier(tiny(), m, 2, rank=2)) for m in ("head", "lora", "full")]
    assert sizes[0] == 2 * 32 + 2 and sizes[0] < sizes[1] < sizes[2]


def test_lora_starts_as_the_original_layer():
    base, x = torch.nn.Linear(6, 4), torch.randn(3, 6)
    assert torch.equal(LoRA(base, 2)(x), base(x))


@pytest.mark.parametrize("method", ["lora", "full"])
def test_tuning_learns_and_moves_only_what_it_should(method):
    torch.manual_seed(0)
    model = Classifier(tiny(), method, 2, rank=2)
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    moving = {n: p.clone() for n, p in model.backbone.named_parameters() if p.requires_grad}
    tune(model, colours, NAMES, LABELS, SMALL, 0, "cpu")
    features = embed(model, colours, NAMES, SMALL, "cpu")
    assert (model.head(features).argmax(1) == torch.tensor(LABELS)).all()
    after = dict(model.named_parameters())
    assert all(torch.equal(after[n], p) for n, p in frozen.items())
    assert any(not torch.equal(after[f"backbone.{n}"], p) for n, p in moving.items())


def test_head_fit_separates_classes_and_never_predicts_an_unseen_one():
    x = torch.cat([torch.randn(50, 5) + 3, torch.randn(50, 5) - 3])
    y = torch.tensor([0] * 50 + [2] * 50)
    predicted = fit_head(x, y, 4)(x)
    assert (predicted == y).float().mean() > 0.97
    assert set(predicted.tolist()) <= {0, 2}


def test_weights_change_which_class_wins():
    x, y = torch.zeros(10, 2), torch.tensor([0] * 8 + [1] * 2)
    assert fit_head(x, y, 2)(x)[0] == 0
    assert fit_head(x, y, 2, torch.tensor([1.0] * 8 + [100.0] * 2))(x)[0] == 1


def test_crops_have_the_right_size_and_centre():
    photos = torch.arange(36, dtype=torch.uint8).view(1, 1, 6, 6).repeat(1, 3, 1, 1)
    assert prepare(photos, 4).shape == (1, 3, 4, 4)
    assert torch.equal(prepare(photos, 4), prepare(photos, 4))
    assert prepare(photos, 4, np.random.default_rng(0)).shape == (1, 3, 4, 4)
    with pytest.raises(ValueError, match="smaller"):
        prepare(photos, 7)


def test_photos_load_in_order(tmp_path):
    for i, name in enumerate(["a.jpg", "b.jpg"]):
        Image.new("RGB", (8, 8), (i * 200, 0, 0)).save(tmp_path / name)
    loaded = load_photos(tmp_path, ["b.jpg", "a.jpg"])
    assert loaded.shape == (2, 3, 8, 8) and loaded[0, 0, 0, 0] > 150 > loaded[1, 0, 0, 0]


def test_wrong_method_is_an_error():
    with pytest.raises(ValueError, match="unknown method"):
        Classifier(tiny(), "magic", 2)
