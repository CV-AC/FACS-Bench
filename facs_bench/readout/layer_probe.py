"""Depth-ladder probe over LLM hidden states (used for the label-efficiency study, Fig. 5).

One full forward pass per frame with `output_hidden_states=True`; the hidden state
is mean-pooled over the IMAGE-TOKEN positions at a ladder of evenly spaced layers
(layer 0 = the post-connector visual tokens the language model ingests, last = the
final LLM block). Per AU, a logistic-regression probe is trained on the
target-minus-neutral difference at every kept layer.

  extract (GPU)  <results>/readout/layer_features/<model>/<regime>_<split>.npz
  ladder  (CPU)  <results>/readout/layer_features/<model>/<regime>_ladder.json

The label-efficiency curves use, for each model, the layer with the best full-data
probe F1 (see facs_bench/readout/label_efficiency.py).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from facs_bench.constants import BENCHMARK_AUS
from facs_bench.data.benchmark import ImageStore, frame_id, load_benchmark
from facs_bench.io import detection_path, load_result, mean_f1
from facs_bench.models import INTERNVL_MODELS, resolve_model_path
from facs_bench.paths import results_dir

DEFAULT_N_LAYERS = 7          # evenly spaced layers kept (incl. embedding + last)

# Large checkpoints are loaded with 4-bit weights to fit on one GPU; the rest in bfloat16.
LARGE_4BIT = {"qwen2.5-vl-32b", "qwen2.5-vl-72b", "qwen3.6-27b", "medgemma-27b", "llama-4-scout"}
INTERNVL_4BIT = {"internvl3.5-38b"}

_IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
_IMG_START_TOKEN   = "<img>"
_IMG_END_TOKEN     = "</img>"


def layer_cache_dir(model: str, root=None) -> Path:
    return results_dir(root) / "readout" / "layer_features" / model


def _pick_layer_idx(n_keep: int, total: int) -> list[int]:
    """Evenly spaced indices into hidden_states (len = num_blocks + 1)."""
    n = min(n_keep, total)
    return sorted(set(np.linspace(0, total - 1, n).round().astype(int).tolist()))


def unique_frames(regime: str, split: str) -> dict:
    """{frame id: (lmdb_path, frame_key)} over target AND neutral frames."""
    frames: dict = {}
    for s in load_benchmark(regime, split)["samples"]:
        frames[frame_id(s)] = (s["lmdb_path"], s["frame_key"])
        frames[frame_id(s, neutral=True)] = (s["neutral_lmdb_path"], s["neutral_frame_key"])
    return frames


# ── GPU extraction ────────────────────────────────────────────────────────────

class LayerEncoder:
    """Full VLM forward; pool hidden states over image-token positions per layer."""

    def __init__(self, model_key: str, n_layers: int):
        import torch
        from transformers import (AutoModelForImageTextToText, AutoProcessor,
                                   BitsAndBytesConfig)
        self.torch = torch
        self.model_key = model_key
        path = resolve_model_path(model_key)
        print(f"Loading {model_key} (full model, hidden-state probe) ...")
        self.processor = AutoProcessor.from_pretrained(path)
        kw = dict(device_map="auto", attn_implementation="sdpa")
        if model_key in LARGE_4BIT:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            kw["torch_dtype"] = torch.bfloat16
        self.model = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()
        self.device = next(self.model.parameters()).device
        self.image_token_id = self._find_image_token_id()
        self.n_layers = n_layers
        self.layer_idx: list[int] | None = None   # resolved on first forward
        print(f"  image_token_id = {self.image_token_id}")

    def _find_image_token_id(self) -> int:
        cfg = self.model.config
        for attr in ("image_token_id", "image_token_index"):
            v = getattr(cfg, attr, None)
            if v is not None:
                return int(v)
            sub = getattr(cfg, "text_config", None)
            if sub is not None and getattr(sub, attr, None) is not None:
                return int(getattr(sub, attr))
        v = getattr(self.processor, "image_token_id", None)
        if v is not None:
            return int(v)
        raise RuntimeError(
            f"{self.model_key}: cannot find image_token_id in config/processor. "
            "Add this family explicitly before extracting.")

    @property
    def layers_kept(self) -> list[int]:
        if self.layer_idx is None:
            raise RuntimeError("call encode() at least once first")
        return self.layer_idx

    def encode(self, img: Image.Image) -> np.ndarray:
        """Return (n_kept_layers, hidden_dim) float32: image-token mean per kept layer."""
        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": ""}]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inp = self.processor(text=text, images=[img], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**inp, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states                      # tuple len L+1, each (1, seq, dim)
        if self.layer_idx is None:
            self.layer_idx = _pick_layer_idx(self.n_layers, len(hs))
            print(f"  hidden_states={len(hs)} layers; probing indices {self.layer_idx}")
        mask = (inp["input_ids"][0] == self.image_token_id)
        if int(mask.sum()) == 0:
            raise RuntimeError(f"{self.model_key}: no image tokens found in sequence")
        vecs = [hs[i][0][mask].mean(0).float().cpu().numpy() for i in self.layer_idx]
        return np.stack(vecs).astype(np.float32)


class InternVLLayerEncoder:
    """InternVL3.5 depth probe via its own extract_feature + language_model forward.

    Mirrors LayerEncoder's interface (.encode -> (n_kept_layers, dim), .layers_kept).
    extract_feature() already runs vision_model + mlp1 (the connector), so the image
    embeddings injected at layer 0 are the post-connector tokens — the same semantic
    location as LayerEncoder's layer 0, keeping the cross-family comparison honest.
    Uses a single 448x448 tile (no dynamic tiling) for a fixed token count per frame.
    """

    def __init__(self, model_key: str, n_layers: int):
        import torch
        import torchvision.transforms as T
        from transformers import AutoModel, BitsAndBytesConfig, Qwen2Tokenizer
        self.torch = torch
        self.model_key = model_key
        path = resolve_model_path(model_key)
        print(f"Loading {model_key} (InternVL full model, hidden-state probe) ...")
        kw = dict(device_map="auto", trust_remote_code=True)
        if model_key in INTERNVL_4BIT:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            kw["torch_dtype"] = torch.bfloat16
        self.model = AutoModel.from_pretrained(path, **kw).eval()
        # InternVL3.5 ships vocab.json+merges.txt (no tokenizer.json); the proven path
        # (see facs_bench/vlm.py) is the slow Qwen2Tokenizer, which avoids sentencepiece/tiktoken.
        self.tokenizer = Qwen2Tokenizer.from_pretrained(path, trust_remote_code=True)
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(_IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = self.img_context_token_id
        self.device = next(self.model.parameters()).device
        self.transform = T.Compose([
            T.Resize((448, 448), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.n_layers = n_layers
        self.layer_idx: list[int] | None = None
        print(f"  img_context_token_id = {self.img_context_token_id}")

    @property
    def layers_kept(self) -> list[int]:
        if self.layer_idx is None:
            raise RuntimeError("call encode() at least once first")
        return self.layer_idx

    def encode(self, img: Image.Image) -> np.ndarray:
        torch = self.torch
        pv = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device, torch.bfloat16)
        with torch.inference_mode():
            vit = self.model.extract_feature(pv)          # (1, num_image_token, C)
            vit = vit.reshape(-1, vit.shape[-1])          # (n_img, C)
            n_img = vit.shape[0]
            prompt = _IMG_START_TOKEN + _IMG_CONTEXT_TOKEN * n_img + _IMG_END_TOKEN + "\n"
            ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
            emb = self.model.language_model.get_input_embeddings()(ids).clone()
            mask = (ids[0] == self.img_context_token_id)
            emb[0, mask] = vit.to(emb.dtype)
            out = self.model.language_model(
                inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                output_hidden_states=True, return_dict=True, use_cache=False)
        hs = out.hidden_states
        if self.layer_idx is None:
            self.layer_idx = _pick_layer_idx(self.n_layers, len(hs))
            print(f"  hidden_states={len(hs)} layers; probing indices {self.layer_idx}")
        if int(mask.sum()) == 0:
            raise RuntimeError(f"{self.model_key}: no image tokens found in sequence")
        vecs = [hs[i][0][mask].mean(0).float().cpu().numpy() for i in self.layer_idx]
        return np.stack(vecs).astype(np.float32)


def make_encoder(model_key: str, n_layers: int):
    if model_key in INTERNVL_MODELS:
        return InternVLLayerEncoder(model_key, n_layers)
    return LayerEncoder(model_key, n_layers)


def extract(model_key: str, regimes: list[str], n_layers: int = DEFAULT_N_LAYERS, root=None) -> None:
    enc = make_encoder(model_key, n_layers)
    for regime in regimes:
        for split in ("train", "test"):
            out = layer_cache_dir(model_key, root) / f"{regime}_{split}.npz"
            if out.exists():
                print(f"[skip] {out}")
                continue
            frames = unique_frames(regime, split)
            store = ImageStore()
            keys, feats = [], []
            for ckey, (lp, fk) in tqdm(frames.items(), desc=f"{model_key} {regime}_{split}"):
                feats.append(enc.encode(store.read(lp, fk)))
                keys.append(ckey)
            store.close()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out,
                     cache_keys=np.array(keys, dtype=object),
                     feats=np.stack(feats).astype(np.float32),   # (n_frames, n_layers, D)
                     layer_idx=np.array(enc.layers_kept, dtype=np.int32))
            print(f"saved {len(keys)} frames → {out}")


# ── CPU ladder probe ──────────────────────────────────────────────────────────
def assemble(model_key: str, regime: str, split: str, root=None):
    """Return (layer_idx, {au: {'y', 'delta' (n, n_layers, D)}}) from cached frames."""
    z = np.load(layer_cache_dir(model_key, root) / f"{regime}_{split}.npz", allow_pickle=True)
    feats = z["feats"]                 # read each array once (NpzFile re-reads on every access)
    cache_keys = z["cache_keys"]
    layer_idx = z["layer_idx"].tolist()
    feat_by_key = {k: feats[i] for i, k in enumerate(cache_keys)}

    per_au: dict = {}
    for s in load_benchmark(regime, split)["samples"]:
        kt, kn = frame_id(s), frame_id(s, neutral=True)
        if kt not in feat_by_key or kn not in feat_by_key:
            continue
        d = per_au.setdefault(s["au"], {"y": [], "delta": []})
        d["y"].append(s["binary_label"])
        d["delta"].append(feat_by_key[kt] - feat_by_key[kn])   # (n_layers, D)
    for au in per_au:
        per_au[au]["y"] = np.array(per_au[au]["y"], dtype=int)
        per_au[au]["delta"] = np.stack(per_au[au]["delta"])    # (n, n_layers, D)
    return layer_idx, per_au


def ladder(model_key: str, regime: str, root=None) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    layer_idx, tr = assemble(model_key, regime, "train", root)
    _,          te = assemble(model_key, regime, "test", root)
    n_layers = len(layer_idx)

    per_layer_f1 = [[] for _ in range(n_layers)]
    for au in BENCHMARK_AUS:
        if au not in tr or au not in te:
            continue
        for li in range(n_layers):
            Xtr, ytr = tr[au]["delta"][:, li, :], tr[au]["y"]
            Xte, yte = te[au]["delta"][:, li, :], te[au]["y"]
            if len(np.unique(ytr)) < 2 or len(yte) == 0:
                continue
            sc = StandardScaler()
            clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, solver="lbfgs")
            clf.fit(sc.fit_transform(Xtr), ytr)
            per_layer_f1[li].append(f1_score(yte, clf.predict(sc.transform(Xte)), zero_division=0))

    native = {c: mean_f1(load_result(detection_path(c, model_key, regime, root=root)))
              for c in ("solo", "reference")}
    print(f"\n{'=' * 60}\nlayer ladder  |  {model_key}  |  {regime}\n{'=' * 60}")
    print(f"native VLM F1:  solo={native['solo']}   reference={native['reference']}")
    print(f"{'layer_idx':<12}{'role':<22}{'mean_F1':>9}")
    print("-" * 44)
    for li, raw in enumerate(layer_idx):
        role = ("embedding/connector" if li == 0 else
                "final LLM layer" if li == n_layers - 1 else "mid LLM")
        f1 = float(np.mean(per_layer_f1[li])) if per_layer_f1[li] else float("nan")
        print(f"{raw:<12}{role:<22}{f1:>9.3f}")

    result = {"layer_idx": layer_idx, "native_f1": native,
              "mean_f1_per_layer": [float(np.mean(x)) if x else None for x in per_layer_f1]}
    out = layer_cache_dir(model_key, root) / f"{regime}_ladder.json"
    json.dump(result, open(out, "w"), indent=2)
    print(f"saved → {out}")
    return result
