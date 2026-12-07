"""Frozen visual encoders used by the Readout probe.

Every wrapper runs the model's vision module to completion on ONE image and
returns the global average-pool of the final visual tokens. All parameters stay
frozen; no layer search or model-specific layer selection is performed.

  Qwen family   `model.model.visual`     (checkpoint loaded with 4-bit weights)
  InternVL3.5   `model.vision_model`     (single 448x448 tile, bfloat16)
  others        `vision_tower` / `vision_model` (bfloat16)
"""

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from facs_bench.models import INTERNVL_MODELS, resolve_model_path
from facs_bench.vlm import INTERNVL_TRANSFORM


class QwenVisualEncoder:
    """
    Frozen visual encoder of the Qwen family (Qwen2.5-VL / Qwen3-VL / Qwen3.5 / Qwen3.6).

    Encodes each image as the global average-pool of the visual tokens returned by
    the vision module → (hidden_dim,). The language model is loaded (4-bit, to fit
    the largest checkpoints) but never called.
    """

    def __init__(self, model_key: str, model_path: str):
        self.model_key = model_key
        print(f"Loading {model_key} (4-bit, visual encoder only used) ...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            quantization_config=quant_cfg,
            device_map="auto",
            attn_implementation="sdpa",
        )
        self._model.eval()
        # Qwen2.5-VL: visual encoder lives at model.model.visual, not model.visual
        self._visual = self._model.model.visual
        self._device = next(self._model.parameters()).device
        print(f"Encoder ready on {self._device}.")

    @torch.inference_mode()
    def encode(self, img: Image.Image) -> np.ndarray:
        """Return global avg-pool of visual tokens: shape (hidden_dim,)."""
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": ""},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        inp = self.processor(text=text, images=[img], return_tensors="pt")
        pv  = inp.pixel_values.to(self._device).to(torch.bfloat16)
        thw = inp.image_grid_thw.to(self._device)
        vf  = self._visual(pv, grid_thw=thw)
        # visual returns BaseModelOutputWithPooling or a plain tensor
        hidden = vf.last_hidden_state if hasattr(vf, "last_hidden_state") else vf
        # hidden: (batch, num_tokens, hidden_dim) or (num_tokens, hidden_dim)
        if hidden.dim() == 3:
            hidden = hidden[0]   # (num_tokens, hidden_dim)
        return hidden.mean(0).float().cpu().numpy()


class InternVLVisualEncoder:
    """Frozen InternVL3.5 visual encoder (InternViT) for CDProbe feature extraction."""

    def __init__(self, model_key: str, model_path: str):
        from transformers import AutoModel
        self.model_key = model_key
        print(f"Loading {model_key} (bfloat16, visual encoder only used) ...")
        self._model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self._model.eval()
        self._vision = self._model.vision_model
        self._device = next(self._model.parameters()).device
        print(f"Encoder ready on {self._device}.")

    @torch.inference_mode()
    def encode(self, img: Image.Image) -> np.ndarray:
        pv = INTERNVL_TRANSFORM(img).unsqueeze(0).to(torch.bfloat16).to(self._device)
        out = self._vision(pv)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        if hidden.dim() == 3:
            hidden = hidden[0]
        return hidden.mean(0).float().cpu().numpy()


class GenericHFVisualEncoder:
    """
    CDProbe encoder for models loaded via AutoModelForImageTextToText
    (Gemma-4, Llama-4, etc.).  Finds the vision tower by trying common
    attribute paths, then avg-pools the token features.
    """

    _VISION_PATHS = [
        "vision_tower",       # Gemma-4
        "vision_model",       # Llama-4
        "visual",             # some older models
    ]

    def __init__(self, model_key: str, model_path: str):
        self.model_key = model_key
        print(f"Loading {model_key} (bfloat16) ...")
        self._processor = AutoProcessor.from_pretrained(model_path)

        self._model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )

        self._model.eval()
        self._vision = self._find_vision_tower()
        self._device = next(self._vision.parameters()).device
        print(f"Vision tower: {type(self._vision).__name__} on {self._device}.")

    def _find_vision_tower(self) -> torch.nn.Module:
        for attr in self._VISION_PATHS:
            if hasattr(self._model, attr):
                return getattr(self._model, attr)
            if hasattr(self._model, "model") and hasattr(self._model.model, attr):
                return getattr(self._model.model, attr)
        raise AttributeError(
            f"Cannot find vision tower in {type(self._model).__name__}. "
            f"Tried: {self._VISION_PATHS}"
        )

    def _get_processor_inputs(self, img: Image.Image) -> dict:
        """
        Build processor inputs that include pixel_values and any vision-specific
        extras (e.g. pixel_position_ids for Gemma-4).  Tries apply_chat_template
        first so that image-token placeholders are inserted automatically.
        """
        # Try via chat template (Gemma-4, Llama-4, etc. require image placeholders)
        try:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text",  "text": ""},
            ]}]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            return self._processor(text=text, images=[img], return_tensors="pt")
        except Exception:
            pass
        # Fallback for processors that accept images + plain text
        return self._processor(images=img, text="", return_tensors="pt")

    @torch.inference_mode()
    def encode(self, img: Image.Image) -> np.ndarray:
        inputs = self._get_processor_inputs(img)
        pv = inputs.get("pixel_values")
        if pv is None:
            raise ValueError("Processor did not return pixel_values")
        pv = pv.to(self._device).to(torch.bfloat16)

        # Pass pixel_values plus any vision-specific extras the tower needs.
        # Gemma-4 processor returns "image_position_ids" but the vision tower
        # forward() expects "pixel_position_ids" — handle both names.
        extra = {}
        for proc_key, tower_key in [
            ("pixel_position_ids", "pixel_position_ids"),
            ("image_position_ids", "pixel_position_ids"),
        ]:
            if proc_key in inputs and tower_key not in extra:
                extra[tower_key] = inputs[proc_key].to(self._device)

        try:
            out = self._vision(pv, **extra)
        except TypeError:
            out = self._vision(pv)

        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        if isinstance(hidden, (list, tuple)):
            hidden = hidden[0]
        if hidden.dim() == 3:
            hidden = hidden[0]
        return hidden.mean(0).float().cpu().numpy()


def create_encoder(model_key: str):
    """Factory: the frozen visual encoder wrapper for a registered model."""
    model_path = resolve_model_path(model_key)
    if "qwen" in model_key:
        return QwenVisualEncoder(model_key, model_path)
    if model_key in INTERNVL_MODELS:
        return InternVLVisualEncoder(model_key, model_path)
    return GenericHFVisualEncoder(model_key, model_path)
