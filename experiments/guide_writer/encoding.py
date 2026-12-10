"""Render the same multimodal prefix for training and inference."""

import torch
from .writer_format import EOT


def encode_messages(processor, source, *, thinking=False, prefill="", max_pixels=262144):
    """Use the same rendered prompt and RGB preprocessing in the writer trainer and inference server."""
    import base64
    import io
    from PIL import Image

    messages, images = [], []
    for message in source:
        content = []
        for part in message["content"]:
            if part["type"] == "image":
                location = io.BytesIO(base64.b64decode(part["base64"])) if "base64" in part else part["path"]
                with Image.open(location) as source_image:
                    im = source_image.convert("RGB")
                scale = min(1, (max_pixels / (im.width * im.height)) ** 0.5)
                if scale < 1:
                    im = im.resize((int(im.width * scale), int(im.height * scale)))
                images.append(im)
                content.append({"type": "image"})
            else:
                content.append({"type": "text", "text": part["text"]})
        messages.append({"role": message["role"], "content": content})
    prompt = (
        processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        + prefill
    )
    kwargs = dict(text=[prompt], return_tensors="pt", padding=True)
    if images:
        kwargs["images"] = images
    return prompt, processor(**kwargs)


def encode_prompt(processor, messages, writer):
    messages = writer.messages(messages)
    _, inputs = encode_messages(
        processor, messages, thinking=writer.mode == "evidence", prefill=writer.prefill
    )
    return inputs


def encode(processor, row, answer, writer, evidence=None):
    inputs = encode_prompt(processor, row["messages"], writer)
    tok = processor.tokenizer
    text = writer.completion(answer, evidence).removesuffix(EOT)
    ids = tok.encode(text, add_special_tokens=False) + [tok.convert_tokens_to_ids(EOT)]
    target = torch.tensor([ids], dtype=torch.long)
    if tok.decode(ids, skip_special_tokens=False) != text + EOT:
        raise ValueError("Writer target did not round-trip through the tokenizer")
    if len(ids) > writer.max_new_tokens:
        raise ValueError(
            f"Writer target needs {len(ids)} tokens including EOS, budget is {writer.max_new_tokens}"
        )
    for key in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
        if key in inputs:
            suffix = target if key == "input_ids" else torch.full_like(target, int(key == "attention_mask"))
            inputs[key] = torch.cat([inputs[key], suffix], dim=1)
    return inputs, target.flatten()
