from contextlib import contextmanager
import math
from pathlib import Path
from PIL import Image
import torch
from torch.nn import functional as F
from .data import absolute_case
from .io import ROOT
from .lora import initialize_owned
from .vision import configure_processor
from .numerics import FrozenHead, Float64Scores, configure_precision

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
SYSTEM = "You FIRST think about the reasoning process as an internal monologue and then provide the final answer.\n The reasoning process MUST BE enclosed within <think> </think> tags. The final answer MUST BE put in \\boxed{}."
EOS = [151645, 151643]


class FloatHead(torch.nn.Module):

    def __init__(self, head):
        super().__init__()
        self.register_buffer("weight", head.weight.detach().float())

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.weight)


class Actor:

    def __init__(
        self, model_path=None, device=None, adapter=None, attention="sdpa", evaluation_only=False
    ):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from .environment import assert_hintfork_environment

        assert_hintfork_environment()
        self.device = torch.device(device or "cuda:0")
        configure_precision()
        model_path = str(model_path or ROOT / "models/Qwen2.5-VL-7B-Instruct")
        if not Path(model_path).is_dir():
            raise FileNotFoundError("Provide the local model directory with --model.")
        from .weights import model_identity

        self.base_identity = model_identity(model_path)
        self.processor = configure_processor(
            AutoProcessor.from_pretrained(model_path, local_files_only=True)
        )
        self.processor.tokenizer.padding_side = "left"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attention,
            local_files_only=True,
        ).to(self.device)
        model.lm_head = FloatHead(model.lm_head) if evaluation_only else FrozenHead(model.lm_head)
        self.model = initialize_owned(model, initial_adapter=adapter)
        self.model.eval()
        self.model.generation_config.eos_token_id = EOS
        self.model.generation_config.pad_token_id = self.processor.tokenizer.pad_token_id

    def prepare(self, cases, *, evaluation=False, on_device=True):
        chats = []
        images = []
        for case in cases:
            case = absolute_case(case)
            if evaluation:
                assert not case.get("assistant_prefix_ids") and "image_mask_seed" not in case
                assert case.get("public_prompt", case["question"]) == case["question"]
                assert case.get("system_prompt", SYSTEM) == SYSTEM
            content = []
            for im in case["images"]:
                with Image.open(im["path"]) as source:
                    image = source.convert("RGB")
                    if evaluation:
                        for mode, bound in [("max", 1000000), ("min", 262144)]:
                            pixels = image.width * image.height
                            if (
                                mode == "max"
                                and pixels > bound
                                or (mode == "min" and pixels < bound)
                            ):
                                factor = math.sqrt(bound / pixels)
                                image = image.resize(
                                    (int(image.width * factor), int(image.height * factor))
                                )
                    images.append(image.copy())
                content.append({"type": "image"})
            content.append({"type": "text", "text": case.get("public_prompt", case["question"])})
            messages = [
                {"role": "system", "content": case.get("system_prompt", SYSTEM)},
                {"role": "user", "content": content},
            ]
            chats.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        kwargs = dict(text=chats, padding=True, return_tensors="pt")
        if images:
            kwargs["images"] = images
        if not evaluation:
            kwargs.update(
                min_pixels=getattr(self, "training_min_pixels", 3136),
                max_pixels=getattr(self, "training_max_pixels", 401408),
            )
        batch = dict(self.processor(**kwargs))
        assert batch["input_ids"].shape[-1] + 2048 <= 8192, "Never silently truncate public inputs."
        return {k: v.to(self.device) for k, v in batch.items()} if on_device else batch

    @contextmanager
    def evaluation_head(self):
        base = self.model.get_base_model()
        original = base.lm_head
        base.lm_head = FloatHead(original)
        try:
            yield
        finally:
            base.lm_head = original

    @torch.no_grad()
    def generate(self, cases, n=1, cap=2048, evaluation=False, return_fence=None):
        self._last_generation_returned = False
        cap = min(cap, 2048 - max((len(c.get("assistant_prefix_ids", [])) for c in cases)))
        assert cap > 0, "The forced prefix consumed the entire common response budget."
        repeated = [case for case in cases for _ in range(n)]
        if len(cases) == 1 and cases[0].get("assistant_prefix_ids"):
            inputs = self.prepare(cases, evaluation=evaluation)
            inputs = {
                k: v.repeat(n, *[1] * (v.ndim - 1)) if k != "pixel_values" else v.repeat(n, 1)
                for k, v in inputs.items()
            }
        else:
            inputs = self.prepare(repeated, evaluation=evaluation)
        self.model.eval()
        self.model.config.use_cache = True
        width = inputs["input_ids"].shape[-1]
        kwargs = dict(
            max_new_tokens=cap,
            do_sample=not evaluation,
            num_beams=1,
            use_cache=True,
            eos_token_id=EOS,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            repetition_penalty=1.0,
        )
        if not evaluation:
            kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
        if not evaluation:
            kwargs["logits_processor"] = [Float64Scores()]
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        sequences = self.model.generate(**inputs, **kwargs)
        self._last_generation_returned = True
        if return_fence is not None:
            return_fence([case["case_id"] for case in repeated])
        output = []
        for i, case in enumerate(repeated):
            ids = sequences[i, width:].tolist()
            stop = next((j for j, t in enumerate(ids) if t in EOS), None)
            if stop is not None:
                ids = ids[: stop + 1]
            prompt = inputs["input_ids"][i][inputs["attention_mask"][i].bool()].tolist()
            output.append(
                dict(
                    case_id=case["case_id"],
                    benchmark=case.get("benchmark"),
                    text=self.processor.tokenizer.decode(ids, skip_special_tokens=True),
                    response_ids=ids,
                    prompt_ids=prompt,
                    tokens=len(ids),
                    stopped_with_EOS=stop is not None,
                    reached_cap=stop is None and len(ids) == cap,
                )
            )
        return output
