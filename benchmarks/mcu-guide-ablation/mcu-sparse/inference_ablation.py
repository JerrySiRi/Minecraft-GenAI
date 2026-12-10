"""Run the pinned Qwen3.5 published controller in its own Transformers runtime."""

import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        weights = os.environ["GAME_SCALING_WEIGHTS"]
        processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            weights, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda").eval()
        adapter = os.environ.get("MCU_ABLATION_ADAPTER", "")
        guide = os.environ.get("MCU_ABLATION_GUIDE", "")
        if adapter:
            from peft import PeftModel, get_peft_model_state_dict
            from safetensors.torch import load_file
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
            expected = load_file(str(Path(adapter) / "adapter_model.safetensors"))
            loaded = get_peft_model_state_dict(model)
            if len(expected) != 372 or expected.keys() != loaded.keys() or not all(
                torch.equal(loaded[k].cpu(), v) for k, v in expected.items()
            ):
                raise RuntimeError("Sparse LoRA tensor verification failed")
            del expected, loaded
            model = model.merge_and_unload().eval()
        tokenizer = processor.tokenizer
        stop_ids = tokenizer.encode("<|action_end|>", add_special_tokens=False)
        stops = [tokenizer.eos_token_id]
        if len(stop_ids) == 1:
            stops.extend(stop_ids)
        sys_prompt = Path(os.environ["GAME_SCALING_PROMPT"]).read_text().strip()
        # Construct the same Transformers stop criterion just once per worker.
        from transformers.generation.stopping_criteria import StopStringCriteria
        end_of_packet = StopStringCriteria(tokenizer, ["<|action_end|>"])
        for line in sys.stdin:
            try:
                batch = json.loads(line)
                images = [Image.open(BytesIO(base64.b64decode(b))).convert("RGB") for b in batch["frames"]]
                messages = [{"role": "system", "content": sys_prompt}]
                for i, image in enumerate(images):
                    prefix = f"\nYour current task is: {batch['task']}\n" if i == 0 else ""
                    if i == 0 and guide:
                        prefix += "Task guide: " + guide + "\n"
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": prefix + "current game screen\n"}, {"type": "image"}]})
                    if i < len(batch["actions"]):
                        messages.append({"role": "assistant", "content": batch["actions"][i]})
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                # The released policy client prefills a closed, empty reasoning turn
                # for direct-action inference. The checkpoint template alone does not.
                prompt += "<think>\n\n</think>\n\n"
                inputs = processor(text=[prompt], images=images, return_tensors="pt").to("cuda")
                torch.manual_seed(batch["seed"])
                with torch.inference_mode():
                    seq = model.generate(**inputs, do_sample=True, temperature=.9, top_p=.99, top_k=0,
                                         max_new_tokens=128, eos_token_id=stops,
                                         stopping_criteria=[end_of_packet], tokenizer=tokenizer)
                tokens = seq[0, inputs.input_ids.shape[1]:].tolist()
                reply = tokenizer.decode(tokens, skip_special_tokens=False).removesuffix("<|im_end|>").strip()
                result = {"generation": reply, "completion_tokens": len(tokens),
                          "input_tokens": int(inputs.input_ids.shape[1]), "sampling_seed": batch["seed"],
                          "prompt": prompt, "image_grid_thw": inputs.image_grid_thw.tolist()}
            except Exception:
                result = {"error": traceback.format_exc()}
            protocol.write(json.dumps(result) + "\n")
            protocol.flush()


if __name__ == "__main__":
    main()
