"""Checkpoint inference, shared by the local GPU and private Modal worker."""

from io import BytesIO
import os

MODEL = "CraftJarvis/JarvisVLA-Qwen2-VL-7B"
REVISION = "27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971"


class JarvisModel:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        checkpoint = os.environ.get("JARVIS_MODEL_PATH", MODEL)
        self.processor = AutoProcessor.from_pretrained(checkpoint, revision=REVISION, local_files_only=True)
        free, _ = torch.cuda.mem_get_info()
        budget = int(free) - 1400 * 1024 ** 2
        if budget <= 0:
            raise RuntimeError("Insufficient free CUDA memory for JarvisVLA")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint, revision=REVISION, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation="sdpa", device_map="auto", max_memory={0: budget, "cpu": "16GiB"},
        ).eval()
        self.gpu = torch.cuda.get_device_name()

    def generate(self, messages, jpeg_images, seed):
        import torch
        from PIL import Image

        images = [Image.open(BytesIO(data)).convert("RGB") for data in jpeg_images]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to("cuda")
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=True, temperature=0.6, top_p=0.99,
                                         top_k=0, max_new_tokens=64)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        return {"token_ids": ids, "generation": self.processor.tokenizer.decode(ids, skip_special_tokens=False),
                "gpu": self.gpu, "sampling_seed": seed, "device_map": self.model.hf_device_map}
