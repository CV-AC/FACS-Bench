"""Loading and querying the open-source VLMs.

One loader shared by all diagnostic tasks. Two inference paths exist:

  * InternVL3.5  — AutoModel + trust_remote_code, queried through `model.chat()`
                   with one 448x448 tile per image;
  * all others   — AutoModelForImageTextToText + the official processor and chat
                   template, greedy decoding.

Decoding is always greedy (`do_sample=False`, i.e. temperature 0).
"""

import torch
from PIL import Image
from torchvision import transforms

from facs_bench.models import INTERNVL_MODELS, resolve_model_path

INTERNVL_TRANSFORM = transforms.Compose([
    transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


class VLM:
    def __init__(self, model_key: str, device_map: str = "auto"):
        self.model_key = model_key
        self.model_path = resolve_model_path(model_key)
        self.is_internvl = model_key in INTERNVL_MODELS

        print(f"Loading {model_key} from {self.model_path} ...")
        if self.is_internvl:
            from transformers import AutoModel, Qwen2Tokenizer
            self.tokenizer = Qwen2Tokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                trust_remote_code=True,
            )
            self.processor = None
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(self.model_path)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                attn_implementation="sdpa",
            )
            self.tokenizer = None
        self.model.eval()
        print("Model loaded.")

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    # ── processor / chat-template path ───────────────────────────────────────
    @torch.inference_mode()
    def generate(
        self,
        messages: list[dict],
        images: "list[Image.Image] | None",
        max_new_tokens: int,
        enable_thinking: "bool | None" = None,
    ) -> str:
        """Greedy generation for a chat-template message list.

        `enable_thinking` is forwarded to the chat template only when it is not
        None (reasoning models); other templates never see the argument.
        """
        tmpl_kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **tmpl_kwargs
        )
        inputs = self.processor(
            text=text,
            images=images if images else None,
            return_tensors="pt",
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True)

    # ── InternVL path ────────────────────────────────────────────────────────
    def internvl_pixel_values(self, *images: Image.Image) -> torch.Tensor:
        return torch.stack([INTERNVL_TRANSFORM(img) for img in images]).to(torch.bfloat16).to(self.device)

    @torch.inference_mode()
    def chat_internvl(self, pixel_values: torch.Tensor, question: str, max_new_tokens: int) -> str:
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)
        return self.model.chat(
            self.tokenizer, pixel_values, question, gen_cfg,
            num_patches_list=[1] * pixel_values.shape[0],
        )

    def release(self) -> None:
        import gc
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
