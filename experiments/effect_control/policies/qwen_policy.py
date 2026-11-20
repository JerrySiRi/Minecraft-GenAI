"""Qwen adapter with finite multimodal context and optional LoRA loading."""

from ..contracts import ACTION_STEPS, PolicyInput


def prompt_for(value: PolicyInput, *, action_steps=ACTION_STEPS) -> str:
    if type(action_steps) is not int or action_steps not in (1, 4):
        raise ValueError("Action duration must be one or four simulator steps")
    history = "\n".join(
        f"Previous action {i}: valid={valid}, start_step={record.start_step}, "
        f"executed_steps={record.executed_steps}, {record.action.to_text()}"
        for i, (record, valid) in enumerate(zip(value.previous_actions, value.action_valid))
    )
    frames = ", ".join(f"step={step} valid={valid}" for step, valid in zip(value.frame_steps, value.frame_valid))
    effect = (
        "First output exactly one line: effect: progress OR effect: stalled OR effect: uncertain. "
        "Describe the visible effect of the previous executed action. Progress means visible "
        "task progress; stalled requires evidence of failed progress; otherwise use uncertain.\n"
        if value.condition == "M" else ""
    )
    duration = "one simulator step" if action_steps == 1 else "four simulator steps"
    camera_duration = "one step" if action_steps == 1 else "four steps"
    return (
        f"Task: {value.task_text}\nImages are chronological: {frames}\n{history}\n"
        f"Choose the next Minecraft keyboard/mouse action. Each decision lasts {duration}.\n"
        + effect +
        "Output exactly this action format, substituting allowed values:\n"
        "action: move=none; pitch=0; yaw=0; attack=0; use=0; jump=0; hotbar=none\n"
        "move: none, forward, back, left, right, forward_left, forward_right, back_left, back_right. "
        f"pitch and yaw: continuous numbers from -180 to 180 degrees TOTAL across {camera_duration}. "
        "Positive pitch looks down; positive yaw turns right. "
        "attack, use and jump: 0 or 1. Do not combine attack and use. hotbar: none or 1 through 9. "
        "Do not output explanations, Markdown or additional fields."
    )


class QwenPolicy:
    def __init__(self, model_path="Qwen/Qwen2.5-VL-3B-Instruct", *, adapter=None,
                 device="cuda", max_new_tokens=128, local_files_only=False, dtype=None,
                 action_steps=ACTION_STEPS):
        if type(action_steps) is not int or action_steps not in (1, 4):
            raise ValueError("Action duration must be one or four simulator steps")
        self.action_steps = action_steps
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=local_files_only,
                                                      min_pixels=448 * 252, max_pixels=448 * 252)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=dtype or (torch.float16 if device == "cuda" else torch.float32),
            device_map=device, attn_implementation="sdpa", local_files_only=local_files_only,
        )
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.model.requires_grad_(False)
        self.metadata = {"model": model_path, "adapter": adapter, "device": device,
                         "max_new_tokens": max_new_tokens, "action_steps": action_steps,
                         "dtype": str(next(self.model.parameters()).dtype),
                         "attention": "sdpa", "do_sample": False,
                         "revision": getattr(self.model.config, "_commit_hash", None)}
        from pathlib import Path
        import json
        provenance = Path(model_path) / "provenance.json"
        if provenance.is_file():
            saved = json.loads(provenance.read_text())
            self.metadata.update(repo=saved["repo"], revision=saved["revision"])

    def predict(self, value: PolicyInput) -> str:
        import torch
        from PIL import Image
        images = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in value.images]
        if any(image.size != (448, 252) for image in images):
            raise ValueError("Policy images must have width 448 and height 252")
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt_for(value, action_steps=self.action_steps)}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                 tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        self.last_metrics = {"image_grid_thw": inputs.image_grid_thw.tolist(),
                             "input_tokens": inputs.input_ids.shape[1]}
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        self.last_metrics["generated_tokens"] = generated.shape[1] - inputs.input_ids.shape[1]
        return self.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)[0]
