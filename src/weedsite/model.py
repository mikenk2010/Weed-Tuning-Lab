"""Three ways of tuning a pretrained vision model: a new head, LoRA adapters, or every weight."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

METHODS = ("head", "lora", "full")
BACKBONE = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"     # the exact weights, for repeat runs
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Settings:
    steps: int = 300
    batch: int = 32
    crop: int = 224
    rank: int = 8
    lora_lr: float = 5e-4
    full_lr: float = 2e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01


class LoRA(nn.Module):
    """A frozen linear layer plus a small trainable low-rank update that starts at zero."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(torch.randn(rank, base.in_features) / rank)
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.down), self.up)


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, method: str, n_classes: int, rank: int = 8):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        self.backbone, self.method = backbone, method
        backbone.requires_grad_(method == "full")
        if method == "lora":
            _add_lora(backbone, rank)
        self.head = nn.Linear(2 * backbone.config.hidden_size, n_classes)

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """The class token next to the average patch."""
        states = self.backbone(pixel_values=pixels).last_hidden_state
        return torch.cat([states[:, 0], states[:, 1:].mean(1)], dim=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(pixels))


def _add_lora(backbone: nn.Module, rank: int) -> None:
    targets = [(parent, name) for parent in backbone.modules()
               for name, child in parent.named_children()
               if isinstance(child, nn.Linear) and name in ("query", "value", "q_proj", "v_proj")]
    if not targets:
        raise ValueError("found no attention layers to adapt")
    for parent, name in targets:
        setattr(parent, name, LoRA(getattr(parent, name), rank))


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_photos(folder: Path, names: Sequence[str]) -> torch.Tensor:
    """Photos as one uint8 tensor, N x 3 x H x W."""
    def one(name: str) -> np.ndarray:
        with Image.open(folder / name) as image:
            return np.asarray(image.convert("RGB"))
    with ThreadPoolExecutor(4) as pool:
        return torch.from_numpy(np.stack(list(pool.map(one, names)))).permute(0, 3, 1, 2)


def prepare(photos: torch.Tensor, crop: int, rng: np.random.Generator | None = None
            ) -> torch.Tensor:
    """Centre crop, or with a generator one random crop and flip per batch; then normalise."""
    spare = photos.shape[-1] - crop
    if spare < 0:
        raise ValueError(f"photos are smaller than the {crop}-pixel crop")
    top, left = (spare // 2, spare // 2) if rng is None else rng.integers(0, spare + 1, 2)
    out = photos[:, :, top:top + crop, left:left + crop].float() / 255
    if rng is not None and rng.random() < 0.5:
        out = out.flip(-1)
    return (out - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)


Loader = Callable[[Sequence[str]], torch.Tensor]


def tune(model: Classifier, load: Loader, names: Sequence[str], labels: Sequence[int],
         settings: Settings, seed: int, device: str) -> float:
    """Train for a fixed number of steps, so every arm gets the same amount of training."""
    rng, model = np.random.default_rng(seed), model.to(device).train()
    body_lr = settings.full_lr if model.method == "full" else settings.lora_lr
    groups = [{"params": model.head.parameters(), "lr": settings.head_lr}]
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    if body:
        groups.append({"params": body, "lr": body_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=settings.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, [g["lr"] for g in groups], total_steps=settings.steps, pct_start=0.1)
    target, loss = torch.tensor(labels), torch.tensor(0.0)
    for _ in range(settings.steps):
        pick = rng.integers(0, len(names), settings.batch)
        pixels = prepare(load([names[i] for i in pick]), settings.crop, rng).to(device)
        loss = F.cross_entropy(model(pixels), target[pick].to(device))
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("the loss is no longer a number")
    return loss.item()


@torch.no_grad()
def embed(model: Classifier, load: Loader, names: Sequence[str], settings: Settings, device: str
          ) -> torch.Tensor:
    model.to(device).eval()
    size = settings.batch * 2
    parts = [model.features(prepare(load(names[i:i + size]), settings.crop).to(device)).cpu()
             for i in range(0, len(names), size)]
    return torch.cat(parts)


def fit_head(x: torch.Tensor, y: torch.Tensor, n_classes: int, weight: torch.Tensor | None = None,
             l2: float = 1e-3) -> Callable[[torch.Tensor], torch.Tensor]:
    """Logistic regression on fixed features. Returns a function from features to labels."""
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / scale
    w = torch.ones(len(y)) if weight is None else weight
    w = w / w.sum()
    coef = torch.zeros(x.shape[1] + 1, n_classes, requires_grad=True)
    seen = torch.zeros(n_classes, dtype=torch.bool)
    seen[y] = True                       # a class with no training photos is never predicted
    optimiser = torch.optim.LBFGS([coef], max_iter=200, line_search_fn="strong_wolfe")

    def scores(features: torch.Tensor) -> torch.Tensor:
        return (features @ coef[:-1] + coef[-1]).masked_fill(~seen, -1e9)

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        value = (w * F.cross_entropy(scores(z), y, reduction="none")).sum()
        value = value + l2 * coef[:-1].square().sum()
        value.backward()
        return value

    optimiser.step(closure)
    return lambda new: scores((new - mean) / scale).detach().argmax(1)
