"""Frozen JarvisVLA evaluated with the shared four-step control protocol."""

import base64
from io import BytesIO
import json
import os
import socket

from ..actions import step_action
from ..contracts import ACTION_STEPS, ANGLES, MOVES, Action
from .jarvis_model import MODEL, REVISION, JarvisModel


def project_action(native):
    """Preserve per-step turn speed up to the nearest representable four-step total."""
    pitch, yaw = map(float, native["camera"])
    totals = [angle * ACTION_STEPS for angle in (pitch, yaw)]
    angles = [min(ANGLES, key=lambda x: (abs(x - total), abs(x))) for total in totals]
    directions = tuple(k for k in ("forward", "back", "left", "right") if native.get(k))
    move = next(k for k, v in MOVES.items() if v == directions)
    slot = next((i for i in range(1, 10) if native.get(f"hotbar.{i}")), None)
    dropped = [k for k in ("sprint", "sneak", "drop", "inventory") if native.get(k)]
    attack, use = bool(native.get("attack")), bool(native.get("use"))
    if attack and use:
        dropped.append("use")
    action = Action(move, *angles, attack, use and not attack, bool(native.get("jump")), slot)
    return action, {"native_buttons": [k for k, v in native.items() if k != "camera" and v],
                    "native_camera": [pitch, yaw], "dropped_buttons": dropped,
                    "camera_error_degrees": [a - b for a, b in zip(angles, totals)]}


class JarvisCodec:
    def __init__(self):
        from jarvisvla.inference.action_mapping import OneActionTokenizer
        self.codec = OneActionTokenizer(tokenizer_type="qwen2_vl")

    def history_token(self, record, valid):
        import numpy as np
        if not valid:
            return self.codec.null_token()
        native = step_action(record.action, {}, 0)
        batched = {key: np.asarray([value]) for key, value in native.items()}
        factored = self.codec.action_transformer.env2policy(batched)
        packed = self.codec.action_mapper.from_factored(factored)
        return self.codec.encode_action((int(packed["buttons"].item()), int(packed["camera"].item())))

    def decode(self, ids):
        from jarvisvla.inference.action_mapping import remap_control_token
        # Upstream silently interprets incomplete generations as a null action.
        # Return invalid text so our runner records a parse error and charges a wait.
        if self.codec.act_beg_id not in ids:
            return None, {"decode_error": "missing_action_start"}
        start = ids.index(self.codec.act_beg_id)
        if self.codec.act_end_id not in ids[start + 1:]:
            return None, {"decode_error": "missing_action_end"}
        end = ids.index(self.codec.act_end_id, start + 1)
        if any(remap_control_token(t)[0] == -1 for t in ids[start + 1:end]):
            return None, {"decode_error": "unknown_control_token"}
        packed = self.codec.decode(ids[start:end + 1])[0]
        factored = self.codec.action_mapper.to_factored(packed)
        native = self.codec.action_transformer.policy2env(factored)
        return project_action(native)


class JarvisPolicy:
    def __init__(self, *, seed):
        self.codec = JarvisCodec()
        self.socket_path = os.environ.get("JARVIS_MODAL_SOCKET")
        self.model = None if self.socket_path else JarvisModel()
        self.seed = seed
        self.metadata = {"name": "JarvisVLA", "checkpoint": MODEL, "revision": REVISION,
                         "dtype": "float16", "backend": "Modal" if self.socket_path else "local",
                         "sampling_seed_rule": "episode_seed + primitive_step",
                         "upstream_decoder_commit": "0aafd2ed0ba9270f40d710440ca70cdc3fa48a11",
                         "sampling_seed": seed, "temperature": 0.6, "top_p": 0.99,
                         "history": 2, "action_chunk_len": 1, "max_new_tokens": 64,
                         "scope": "external_baseline_on_development_arenas"}

    def generate(self, messages, images, seed):
        if self.model is not None:
            return self.model.generate(messages, images, seed)
        request = {"messages": messages, "images": [base64.b64encode(im).decode() for im in images],
                   "seed": seed}
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(360)
            conn.connect(self.socket_path)
            conn.sendall(json.dumps(request).encode() + b"\n")
            with conn.makefile("rb") as response:
                result = json.loads(response.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def predict(self, value):
        from PIL import Image

        if len(value.images) != 3:
            raise ValueError("JarvisVLA requires three decision-boundary observations")
        images, messages = [], []
        for index, frame in enumerate(value.images):
            # Upstream sends the RGB screenshot through JPEG before Qwen preprocessing.
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            buffer = BytesIO()
            image.save(buffer, format="JPEG")
            images.append(buffer.getvalue())
            prompt = (value.task_text if index == 0 else "") + "\nobservation: \n"
            messages.append({"role": "user", "content": [{"type": "text", "text": prompt},
                                                         {"type": "image"}]})
            if index < 2:
                token = self.codec.history_token(value.previous_actions[index], value.action_valid[index])
                messages.append({"role": "assistant", "content": [{"type": "text", "text": token + "\n"}]})
        result = self.generate(messages, images, self.seed + value.frame_steps[-1])
        action, details = self.codec.decode(result["token_ids"])
        self.last_metrics = {**result, **details}
        return action.to_text() if action is not None else "invalid_jarvis_action"
