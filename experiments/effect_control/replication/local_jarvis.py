"""Run a frozen JarvisVLA input-format experiment with the existing game scorer."""

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    TopPLogitsWarper,
)

from experiments.effect_control.env_factory import make_env, read_telemetry
from experiments.effect_control.contracts import Action
from experiments.effect_control.evaluation.episode_guard import EpisodeGuard
from experiments.effect_control.evaluation.runner import EpisodeRecorder, run_episode, save_png
from experiments.effect_control.launch import isolated_environment, supervise
from experiments.effect_control.policies.jarvis_model import MODEL, REVISION, JarvisModel
from experiments.effect_control.policies.jarvisvla import JarvisCodec
from experiments.effect_control.runtime import runtime_root
from experiments.effect_control.tasks.definitions import TASKS
from experiments.effect_control.tasks.evaluators import make_evaluator


CHOICES = [
    ("Mine the block under the crosshair", Action(attack=True)),
    ("Walk forward", Action(move="forward")),
    ("Walk forward while mining", Action(move="forward", attack=True)),
    ("Walk backward", Action(move="back")),
    ("Sidestep left", Action(move="left")),
    ("Sidestep right", Action(move="right")),
    ("Aim the camera higher", Action(pitch=-20)),
    ("Aim the camera lower", Action(pitch=20)),
    ("Turn the camera left", Action(yaw=-20)),
    ("Turn the camera right", Action(yaw=20)),
    ("Jump", Action(jump=True)),
    ("Use or place the item in hand", Action(use=True)),
    ("Jump and use or place the item in hand", Action(jump=True, use=True)),
    ("Jump and switch to hotbar slot 1", Action(jump=True, hotbar=1)),
    ("Jump and switch to hotbar slot 2", Action(jump=True, hotbar=2)),
    ("Select hotbar slot 1", Action(hotbar=1)),
    ("Select hotbar slot 2", Action(hotbar=2)),
    ("Wait", Action()),
    ("Aim slightly higher", Action(pitch=-5)),
    ("Aim slightly lower", Action(pitch=5)),
    ("Turn slightly left", Action(yaw=-5)),
    ("Turn slightly right", Action(yaw=5)),
]

MECHANICS = {
    "collect_dirt": "Aim the shovel at brown dirt. After a block breaks, walk over the small dropped item to pick it up. Aim at another dirt block and collect its drop as well.",
    "collect_oak_logs": "Use the axe on a brown oak log under the crosshair. After it breaks, pick up the dropped item by walking near it. Look above or below the gap for the remaining logs.",
    "dig3_fill1": "Dig the three dirt blocks beneath your feet. Once the hole is three blocks deep, stop mining. Select dirt from the hotbar, jump and place dirt beneath you so only the bottom cell is filled.",
}

COMBINED_CHOICES = [
    ("Mine the block at the center of the screen with the item in hand", Action(attack=True)),
    ("Walk forward to collect a dropped item or approach the target", Action(move="forward")),
    ("Aim higher and mine", Action(pitch=-20, attack=True)),
    ("Aim lower and mine", Action(pitch=20, attack=True)),
    ("Turn left to face a different block", Action(yaw=-20)),
    ("Turn right to face a different block", Action(yaw=20)),
    ("Step backward", Action(move="back")),
    ("Jump in place", Action(jump=True)),
    ("Switch to hotbar slot 2", Action(hotbar=2)),
    (
        "Jump and use the item from hotbar slot 2 to place a block underneath",
        Action(jump=True, use=True, hotbar=2),
    ),
    ("Use the item already in hand", Action(use=True)),
    ("Wait without acting", Action()),
]


class LocalPolicy:
    def __init__(self, args):
        self.args = args
        self.codec = JarvisCodec()
        if args.precision == "fp16":
            backend = JarvisModel()
            self.processor, self.model = backend.processor, backend.model
        else:
            self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                MODEL,
                revision=REVISION,
                local_files_only=True,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
                device_map={"": 0},
                quantization_config=quant,
            ).eval()
        self.metadata = {
            "name": "JarvisVLA",
            "variant": args.variant,
            "precision": args.precision,
            "checkpoint": MODEL,
            "revision": REVISION,
            "frozen": True,
            "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "temperature": args.temperature,
            "gpu": torch.cuda.get_device_name(),
        }
        self.last_metrics = {}
        self.reference_checks = []
        self.use_proposals = args.precision == "fp16"
        self.history = deque(maxlen=2)
        self.proposal = self.processor.tokenizer.encode(
            "['" + self.codec.codec.null_token() + "']\n<|im_end|>", add_special_tokens=False
        )

    def predict(self, value):
        # A one-image user message, as used in the released h=0 mining samples.
        im = Image.fromarray(value.images[-1]).convert("RGB")
        buf = BytesIO()
        im.save(buf, format="JPEG")
        image = Image.open(BytesIO(buf.getvalue())).convert("RGB")
        if self.args.variant in ("visual-choice", "visual-combo"):
            return self.visual_choice(value, image)
        instruction = value.task_text
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": instruction + "\nobservation: \n"}, {"type": "image"}],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        seed = self.args.seed + value.frame_steps[-1]
        ids = self.generate(prompt, [image], seed)
        action, details = self.codec.decode(ids)
        self.last_metrics = {
            **details,
            "token_ids": ids,
            "sampling_seed": seed,
            "generation": self.processor.tokenizer.decode(ids, skip_special_tokens=False),
        }
        return action.to_text() if action is not None else "invalid_jarvis_action"

    @torch.inference_mode()
    def visual_choice(self, value, image):
        combo = self.args.variant == "visual-combo"
        choices = COMBINED_CHOICES if combo else CHOICES
        previous = []
        for record, valid in zip(value.previous_actions, value.action_valid):
            if valid:
                previous.append(
                    next((label for label, act in choices if act == record.action), record.action.to_text())
                )
        history = ", then ".join(previous) or "none yet"
        question = (
            f"Minecraft goal: {value.task_text}\nPrevious controls: {history}. "
            "Look at the crosshair, blocks, dropped items, and hotbar in this current first-person view. "
            "Mined drops are picked up by walking near them. Select the next control to make progress on the goal. "
            "You can jump while placing a block underneath yourself. Reply with just one option letter.\n"
        )
        # Different orderings reduce preference for a particular answer letter.
        if combo:
            question += (
                next((MECHANICS[k] for k, t in TASKS.items() if t.text == value.task_text), "") + "\n"
            )
        count = len(choices)
        orders = [list(range(count)), list(reversed(range(count)))]
        prompts = []
        for order in orders:
            options = "\n".join(f"{chr(65+i)}. {choices[j][0]}" for i, j in enumerate(order))
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": question + options}],
                }
            ]
            prompts.append(
                self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=prompts, images=[image, image], padding=True, return_tensors="pt").to(
            "cuda"
        )
        labels = [
            self.processor.tokenizer.encode(chr(65 + i), add_special_tokens=False) for i in range(count)
        ]
        assert all(len(tokens) == 1 for tokens in labels)
        logits = self.model(**inputs).logits[:, -1, :].float()
        selected = logits[:, [l[0] for l in labels]].log_softmax(-1)
        scores = (selected[0] + selected[1].flip(0)) * 0.5
        torch.manual_seed(self.args.seed + value.frame_steps[-1])
        index = torch.multinomial((scores / self.args.temperature).softmax(-1), 1).item()
        self.last_metrics = {
            "choice": choices[index][0],
            "scores": scores.tolist(),
            "options": [s for s, _ in choices],
        }
        return choices[index][1].to_text()

    def generate(self, prompt, images, seed):
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt").to("cuda")
        if seed is not None:
            torch.manual_seed(seed)
        if self.use_proposals:
            proposed = self.verified_decode(inputs)
            if len(self.reference_checks) >= 2:
                return proposed
            if seed is not None:
                torch.manual_seed(seed)
        with torch.inference_mode():
            response = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=self.args.temperature,
                top_p=0.99,
                top_k=0,
                max_new_tokens=64,
            )
        reference = response[0, inputs.input_ids.shape[1] :].tolist()
        if self.use_proposals:
            self.use_proposals = proposed == reference
            self.reference_checks.append({"seed": seed, "reference": reference, "proposed": proposed,
                                          "match": self.use_proposals})
        return reference

    @torch.inference_mode()
    def verified_decode(self, inputs):
        """Batch teacher-forced positions, sampling only after their prefix has matched."""
        generated = []
        proposal = self.proposal
        cache = None
        prompt_length = inputs.input_ids.shape[1]
        top_p = TopPLogitsWarper(0.99)
        eos = set(
            self.model.generation_config.eos_token_id
            if isinstance(self.model.generation_config.eos_token_id, list)
            else [self.model.generation_config.eos_token_id]
        )
        while len(generated) < 64:
            guesses = proposal[len(generated) : len(generated) + 12] or [151645]
            extra = generated + guesses[:-1]
            ids = inputs.input_ids.new_tensor([extra]).expand(inputs.input_ids.shape[0], -1)
            ids = torch.cat([inputs.input_ids, ids], dim=1)
            mask = torch.cat(
                (inputs.attention_mask, torch.ones_like(ids[:, inputs.input_ids.shape[1] :])), dim=1
            )
            cached = 0 if cache is None else cache.get_seq_length()
            positions = torch.arange(cached, ids.shape[1], device=ids.device)
            # Only the final positions are sampled. Earlier vocabulary projections are unnecessary.
            hook = self.model.lm_head.register_forward_pre_hook(
                lambda mod, args: (args[0][:, -len(guesses) :, :],)
            )
            try:
                result = self.model(
                    input_ids=ids[:, cached:],
                    attention_mask=mask,
                    pixel_values=inputs.pixel_values if cache is None else None,
                    image_grid_thw=inputs.image_grid_thw if cache is None else None,
                    use_cache=True, past_key_values=cache, cache_position=positions,
                )
                logits = result.logits.float()
                cache = result.past_key_values
            finally:
                hook.remove()
            for index, guess in enumerate(guesses):
                distribution = logits[:, index, :]
                scores = top_p(ids, distribution / self.args.temperature)
                token = torch.multinomial(scores.softmax(-1), 1).item()
                generated.append(token)
                if token in eos or len(generated) == 64:
                    self.proposal = list(generated)
                    return generated
                if token != guess:
                    break
            # Discard the unused guessed suffix. The newly sampled token is the next input.
            cache.crop(prompt_length + len(generated) - 1)

    def native_action(self, rgb, instruction, seed):
        from jarvisvla.inference.processor_wrapper import ProcessorWrapper

        processor = ProcessorWrapper()
        image = processor.create_image_input(rgb)
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        image = Image.open(BytesIO(buffer.getvalue())).convert("RGB")
        if not self.history:
            self.history.extend([(image, self.codec.codec.null_token())] * 2)
        chats = []
        images = []
        for i, (im, reply) in enumerate([*self.history, (image, None)]):
            text = (instruction if i == 0 else "") + "\nobservation: \n"
            chats.append({"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]})
            images.append(im)
            if reply is not None:
                chats.append({"role": "assistant", "content": [{"type": "text", "text": reply + "\n"}]})
        prompt = self.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
        ids = self.generate(prompt, images, seed)
        reply = self.processor.tokenizer.decode(ids, skip_special_tokens=False).removesuffix("<|im_end|>")
        self.history.append((image, reply))
        official = self.codec.codec
        packed = official.decode(ids)[0]
        action = official.action_transformer.policy2env(official.action_mapper.to_factored(packed))
        details = {"token_ids": ids, "generation": reply, "sampling_seed": seed}
        if self.reference_checks and self.reference_checks[-1]["seed"] == seed:
            details["reference_check"] = self.reference_checks[-1]
        return action, details


def run_native(env, policy, args):
    """Use per-frame native controls, keeping the project's fixture and scoring."""
    task = TASKS[args.task]
    log = EpisodeRecorder(args.output, save_png)
    log.write_json(
        "metadata.json",
        {
            "task": asdict(task),
            "seed": args.seed,
            "policy": policy.metadata,
            "max_steps": 600,
            "control": "one native action per 640x360 frame",
        },
    )
    _, info = env.reset()
    evaluator = make_evaluator(task, read_telemetry(info, require_blocks=bool(task.target_column)))
    guard = EpisodeGuard(info, task)

    def telemetry(info):
        return {k: v for k, v in info.items() if k != "pov"}

    log.write_json("initial_telemetry.json", telemetry(info))
    log.frame(0, info["pov"])
    reason = "step_limit"
    for step in range(1, 601):
        action, trace = policy.native_action(info["pov"], task.text, args.seed + step - 1)
        log.append("decisions.jsonl", {"step": step, "action": action, **trace})
        _, _, terminated, truncated, info = env.step(action)
        log.frame(step, info["pov"])
        log.append("telemetry.jsonl", {"step": step, "info": telemetry(info)})
        boundary = guard.check(info)
        if boundary:
            reason = boundary
            break
        score = evaluator.update(read_telemetry(info, require_blocks=bool(task.target_column)))
        log.append("evaluator.jsonl", {"step": step, **asdict(score)})
        if score.success or terminated or truncated:
            reason = "success" if score.success else "environment_end"
            break
    result = {
        "status": "completed" if evaluator.result.available else "evaluation_unavailable",
        "success": evaluator.result.success if evaluator.result.available else None,
        "task_id": args.task,
        "seed": args.seed,
        "condition": "JarvisVLA",
        "stop_reason": reason,
        "steps": step,
        "decisions": step,
        "metrics": evaluator.result.metrics,
    }
    log.write_json("result.json", result)
    return result


@contextmanager
def queued_runtime():
    """Queue local experiments on the same runtime lock used by the main harness."""
    import fcntl

    with (runtime_root() / ".effect-control-session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variant", choices=["single", "native", "visual-choice", "visual-combo"], default="single"
    )
    parser.add_argument("--precision", choices=["fp16", "nf4"], default="fp16")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        source = runtime_root()

        def command(episode):
            return [
                sys.executable,
                "-u",
                __file__,
                "--worker",
                "--task",
                args.task,
                "--seed",
                str(args.seed),
                "--variant",
                args.variant,
                "--precision",
                args.precision,
                "--temperature",
                str(args.temperature),
                "--output",
                str(episode),
            ]

        with queued_runtime():
            result = supervise(
                command,
                args.output,
                max_attempts=2,
                startup_timeout=300,
                episode_timeout=7200,
                environment_factory=lambda directory: isolated_environment(directory, source),
            )
        return 0 if result["status"] == "completed" else 1
    policy = LocalPolicy(args)
    env = make_env(TASKS[args.task], args.seed)
    try:
        if args.variant == "native":
            result = run_native(env, policy, args)
        else:
            result = run_episode(
                env,
                policy,
                TASKS[args.task],
                condition="JarvisVLA",
                seed=args.seed,
                max_steps=600,
                output=args.output,
            )
    finally:
        env.close()
    print(json.dumps({k: result[k] for k in ("status", "success", "stop_reason", "steps", "metrics")}))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
