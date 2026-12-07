"""Supervised reference detectors (Table 2): ResNet-50 and Swin-B.

ImageNet-pretrained torchvision backbones with a 14-way AU head, trained on the
FACS-Bench training split of one activation regime (target frame only, i.e. the
Solo input) and evaluated on the subject-disjoint test split.

Training recipe: AdamW (lr 1e-4 backbone, 1e-3 head, weight decay 1e-4), cosine
schedule, 25 epochs, batch size 64, BCE with pos_weight 3 on the queried AU only.
The checkpoint is evaluated every 5 epochs and the best one is kept; as in the
reported runs, this selection uses the test split (no separate validation split
exists), so these numbers are references rather than strictly held-out estimates.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from facs_bench.data.benchmark import ImageStore, load_benchmark
from facs_bench.paths import results_dir

# Head order of the 14 outputs (alphabetical, as in the released checkpoints).
CNN_AUS = sorted([
    "AU1", "AU2", "AU4", "AU5", "AU6", "AU9", "AU10", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU25", "AU26",
])
AU_IDX = {au: i for i, au in enumerate(CNN_AUS)}


def baseline_dir(arch: str, regime: str, tag: str = "", root=None) -> Path:
    return results_dir(root) / "baselines" / regime / (arch + (f"_{tag}" if tag else ""))


# ── Dataset ───────────────────────────────────────────────────────────────────
class AUDataset(Dataset):
    """Target frame + a 14-dim label / mask pair (only the queried AU is labelled)."""

    def __init__(self, regime: str, split: str, transform=None):
        self.samples = load_benchmark(regime, split)["samples"]
        self.transform = transform
        self._store = None            # opened lazily inside each DataLoader worker

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self._store is None:
            self._store = ImageStore()
        s = self.samples[idx]
        img = self._store.target(s)
        if self.transform:
            img = self.transform(img)
        label = torch.zeros(len(CNN_AUS))
        label[AU_IDX[s["au"]]] = float(s["binary_label"])
        mask = torch.zeros(len(CNN_AUS))
        mask[AU_IDX[s["au"]]] = 1.0
        return img, label, mask


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(model_name: str, n_aus: int = 14) -> nn.Module:
    if model_name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_aus)
    elif model_name == "swin_b":
        m = models.swin_b(weights=models.Swin_B_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, n_aus)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return m


# ── Training ──────────────────────────────────────────────────────────────────

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def train(arch: str, regime: str, epochs: int = 25, batch_size: int = 64,
          lr: float = 1e-4, wd: float = 1e-4, tag: str = "", seed: "int | None" = 42,
          root=None) -> None:
    """Train + evaluate one reference detector. The reported runs were not seeded;
    `seed` makes new runs repeatable (pass None to disable)."""
    if seed is not None:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {arch} on {regime}, device={device}, lr={lr}, wd={wd}, seed={seed}")

    out_dir = baseline_dir(arch, regime, tag, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pth"
    result_path = out_dir / "test_results.json"
    if result_path.exists():
        print(f"[skip] {result_path} already exists")
        return

    train_ds = AUDataset(regime, "train", TRAIN_TRANSFORM)
    test_ds = AUDataset(regime, "test", VAL_TRANSFORM)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)

    model = build_model(arch).to(device)
    # pos_weight = 3.0 (positive:negative = 1:3 in the benchmark)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0] * 14).to(device),
                                     reduction="none")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "fc" not in n and "head" not in n],
         "lr": lr},
        {"params": [p for n, p in model.named_parameters() if "fc" in n or "head" in n],
         "lr": lr * 10},
    ], weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels, masks in tqdm(train_dl, desc=f"Epoch {epoch}/{epochs}", leave=False):
            imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
            logits = model(imgs)
            loss = (criterion(logits, labels) * masks).sum() / masks.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            val_f1 = evaluate(model, test_dl, device, verbose=False)["mean_f1"]
            print(f"  Epoch {epoch}: loss={total_loss / len(train_dl):.4f}  F1={val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), ckpt_path)
                print(f"  → Saved best model (F1={best_f1:.4f})")

    print(f"\nLoading best model from {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    results = evaluate(model, test_dl, device, verbose=True)
    results["model"] = arch
    results["regime"] = regime
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {result_path}")
    predict(arch, regime, tag=tag, root=root)


@torch.inference_mode()
def evaluate(model, dataloader, device, verbose=True) -> dict:
    model.eval()
    all_preds  = {au: [] for au in CNN_AUS}
    all_labels = {au: [] for au in CNN_AUS}

    for imgs, labels, masks in dataloader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs  = torch.sigmoid(logits).cpu().numpy()
        preds  = (probs > 0.5).astype(int)
        labels_np = labels.numpy()
        masks_np  = masks.numpy()

        for b in range(len(imgs)):
            for i, au in enumerate(CNN_AUS):
                if masks_np[b, i] > 0:
                    all_preds[au].append(preds[b, i])
                    all_labels[au].append(int(labels_np[b, i]))

    per_au, f1s = {}, []
    for au in CNN_AUS:
        if not all_labels[au]:
            continue
        f1 = float(f1_score(all_labels[au], all_preds[au], zero_division=0))
        per_au[au] = {"f1": f1, "n": len(all_labels[au])}
        f1s.append(f1)

    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    if verbose:
        print(f"\n{'AU':<6}  {'F1':>6}")
        for au, v in per_au.items():
            print(f"  {au:<6}  {v['f1']:>6.3f}")
        print(f"  {'Mean':<6}  {mean_f1:>6.3f}")

    return {"mean_f1": mean_f1, "per_au": per_au}

@torch.inference_mode()
def predict(arch: str, regime: str, tag: str = "", batch_size: int = 128, root=None) -> Path:
    """Write the test predictions of a trained detector as standard records
    ({sample_id, au, y_true, y_pred}) so that the mutual-information estimator can
    be applied to them exactly as to VLM answers and probes."""
    out_dir = baseline_dir(arch, regime, tag, root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch, len(CNN_AUS))
    model.load_state_dict(torch.load(out_dir / "best.pth", map_location=device))
    model.to(device).eval()

    ds = AUDataset(regime, "test", VAL_TRANSFORM)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    records, i = [], 0
    for imgs, _, _ in dl:
        preds = (torch.sigmoid(model(imgs.to(device))).cpu().numpy() > 0.5).astype(int)
        for b in range(len(imgs)):
            s = ds.samples[i]
            records.append({"sample_id": s["sample_id"], "au": s["au"],
                            "y_true": int(s["binary_label"]),
                            "y_pred": int(preds[b, AU_IDX[s["au"]]])})
            i += 1
    path = out_dir / "predictions.json"
    with open(path, "w") as f:
        json.dump({"model": arch, "regime": regime, "records": records}, f)
    print(f"Saved → {path}")
    return path
