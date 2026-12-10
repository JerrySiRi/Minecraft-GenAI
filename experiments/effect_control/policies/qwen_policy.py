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


class ThinkingBudget:
    """Reserve completion tokens for the action when native thinking runs long."""
    def __init__(self, prompt_length, budget, end_token):
        self.limit = prompt_length + budget
        self.end_token = end_token
        self.closed = False
        self.forced = False

    def __call__(self, input_ids, scores):
        if self.closed:
            return scores
        if input_ids[0, -1].item() == self.end_token:
            self.closed = True
        elif input_ids.shape[1] >= self.limit:
            self.forced = True
            scores = scores.new_full(scores.shape, -float("inf"))
            scores[:, self.end_token] = 0
        return scores


class QwenPolicy:
    def __init__(self, model_path="Qwen/Qwen2.5-VL-3B-Instruct", *, adapter=None,
                 device="cuda", max_new_tokens=128, local_files_only=False, dtype=None,
                 action_steps=ACTION_STEPS):
        if type(action_steps) is not int or action_steps not in (1, 4):
            raise ValueError("Action duration must be one or four simulator steps")
        self.action_steps = action_steps
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=local_files_only,
                                                      min_pixels=448 * 252, max_pixels=448 * 252)
        self.model = AutoModelForImageTextToText.from_pretrained(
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
        content = [{"type": "image"} for _ in value.images] + [{"type": "text", "text": prompt_for(value, action_steps=self.action_steps)}]
        return self.generate(value.images, [{"role": "user", "content": content}])

    def generate(self, frames, messages, *, native_thinking=False, vocabulary=None) -> str:
        import torch
        from PIL import Image
        images = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in frames]
        if any(image.size != (448, 252) for image in images):
            raise ValueError("Policy images must have width 448 and height 252")
        text = self.processor.apply_chat_template(messages,
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=native_thinking)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        self.last_metrics = {"image_grid_thw": inputs.image_grid_thw.tolist(),
                             "input_tokens": inputs.input_ids.shape[1]}
        inputs = inputs.to(self.model.device)
        processors = []
        delimiter = None
        if native_thinking:
            delimiter = self.processor.tokenizer.convert_tokens_to_ids("</think>")
            budget = ThinkingBudget(inputs.input_ids.shape[1], self.max_new_tokens - 129, delimiter)
            processors.append(budget)
        if vocabulary is not None:
            from .grounded_format import GroundedLogitsProcessor
            processors.append(GroundedLogitsProcessor(vocabulary, inputs.input_ids.shape[1], delimiter))
        generation_options = {}
        if vocabulary is not None or native_thinking:
            # Some local checkpoints stop on end-of-text, while their chat grammar ends on im_end.
            eos = self.model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            generation_options["eos_token_id"] = list(dict.fromkeys(
                token for token in [*eos_ids, self.processor.tokenizer.eos_token_id] if token is not None))
        with torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
                                            logits_processor=processors, **generation_options)
        output = generated[0, inputs.input_ids.shape[1]:].tolist()
        self.last_metrics["generated_tokens"] = len(output)
        if native_thinking:
            self.last_metrics["reasoning_forced_close"] = budget.forced
            if delimiter not in output:
                self.last_metrics.update(reasoning_complete=False, final_tokens=0)
                return ""
            boundary = output.index(delimiter) + 1
            self.last_metrics.update(reasoning_complete=True, reasoning_tokens=boundary)
            output = output[boundary:]
        self.last_metrics["final_tokens"] = len(output)
        return self.processor.decode(output, skip_special_tokens=True)
