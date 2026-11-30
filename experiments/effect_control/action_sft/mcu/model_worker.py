"""Run inference in the model's Python environment. Read one conversation per line."""
import argparse
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


HERE = Path(__file__).resolve().parent


def answer(messages, processor, model, device):
    images = []
    for message in messages:
        for block in message["content"]:
            if block["type"] == "image":
                with Image.open(BytesIO(base64.b64decode(block["base64"]))) as im:
                    images.append(im.convert("RGB"))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=images, return_tensors="pt").to(device)
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=False, use_cache=True, max_new_tokens=160,
                                eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id)
    return processor.tokenizer.decode(output[0, batch.input_ids.shape[1]:], skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        config = json.loads((HERE / "adapter/adapter_config.json").read_text())
        source = os.environ.get("MCU_GS_BASE") or config["base_model_name_or_path"]
        device = os.environ.get("MCU_GS_DEVICE", "cuda")
        torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(source, revision=config["revision"])
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source, revision=config["revision"], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        if not args.base_only:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, HERE / "adapter")
        model.eval()
        for line in sys.stdin:
            response = answer(json.loads(line), processor, model, device)
            peak = torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0
            print(json.dumps({"text": response, "peak_gpu_bytes": peak}), file=wire, flush=True)


if __name__ == "__main__":
    main()
