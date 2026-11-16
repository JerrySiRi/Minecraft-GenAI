"""Frozen Qwen grounding plus explicit, bounded visual control mechanics.

This is a separate system experiment, not the original B0/B2 policy or an SFT model.
The only policy inputs are RGB images, task text and executed action history.
"""

from dataclasses import asdict
import json
import math
import time

from ..contracts import Action


def parse_grounding(text):
    cleaned = text.strip()
    if cleaned.startswith('```') and cleaned.endswith('```'):
        cleaned = '\n'.join(cleaned.splitlines()[1:-1])
    value = json.loads(cleaned)
    if not isinstance(value, dict) or set(value) != {'target', 'point', 'effect', 'note'}:
        raise ValueError('Expected target, point, effect and note fields')
    if value['target'] not in ('block', 'drop', 'none'):
        raise ValueError('Unknown target type')
    if value['effect'] not in ('progress', 'stalled', 'uncertain'):
        raise ValueError('Unknown visible effect')
    if not isinstance(value['note'], str) or len(value['note']) > 240:
        raise ValueError('Invalid short observation')
    point = value['point']
    if value['target'] == 'none':
        if point is not None:
            raise ValueError('No target requires a null point')
    else:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError('Expected [x,y] point')
        for component, limit in zip(point, (448, 252)):
            if type(component) not in (int, float) or not math.isfinite(component) or not 0 <= component < limit:
                raise ValueError('Point outside the full image')
    return value


def grounding_to_action(grounding):
    """Camera angles derived from full-frame pixels and the configured 70-degree FOV."""
    if grounding['target'] == 'none':
        return Action(yaw=20), 'search'
    x, y = grounding['point']
    focal = 448 / (2 * math.tan(math.radians(70 / 2)))
    yaw = math.degrees(math.atan((x - 224) / focal))
    pitch = math.degrees(math.atan((y - 126) / focal))

    def quantize(angle):
        if abs(angle) <= 3:
            return 0
        return (1 if angle > 0 else -1) * min((5, 20), key=lambda v: abs(abs(angle) - v))

    pitch, yaw = quantize(pitch), quantize(yaw)
    if pitch or yaw:
        return Action(pitch=pitch, yaw=yaw), 'aim'
    if grounding['target'] == 'block':
        return Action(attack=True), 'mine'
    return Action(move='forward'), 'pickup'


class VisualHarnessPolicy:
    def __init__(self, base_policy):
        self.base = base_policy
        self.previous_grounding = None
        self.metadata = {**base_policy.metadata, 'name': 'qwen_visual_grounding_harness_v2',
                         'display_label': 'Qwen VL 3B + visual harness',
                         'experiment': 'frozen_Qwen_plus_visual_skill_controller_not_trained_B2',
                         'controller': 'pixel-to-camera, centered block->attack, centered drop->forward, no target->scan',
                         'raw_privileged_telemetry_input': False, 'max_new_tokens': 160,
                         'max_format_retries': 1, 'image_history': 'previous and current full images; no crop or previous predicted coordinates',
                         'horizontal_fov_degrees': 70,
                         'aim_deadband_degrees': 3, 'primitive_steps_per_action_max': 4}
        self.last_metrics = {}

    def predict(self, value):
        import torch
        from PIL import Image
        # Remove padding; preserve each real decision boundary exactly once.
        selected = []
        seen = set()
        for image, step, valid in zip(value.images, value.frame_steps, value.frame_valid):
            if valid and step not in seen:
                selected.append((step, image if isinstance(image, Image.Image) else Image.fromarray(image)))
                seen.add(step)
        selected = selected[-2:]
        current = selected[-1][1]
        if current.size != (448,252):
            raise ValueError('Harness expects a 448x252 full view')
        history = [{'action': asdict(a.action), 'steps': a.executed_steps, 'valid': valid}
                   for a, valid in zip(value.previous_actions, value.action_valid)]
        repeated = (all(value.action_valid) and value.previous_actions[0].action == value.previous_actions[1].action)
        prompt = (
            f'Task: {value.task_text}\n'
            'You select a visible target for an external Minecraft controller. Do not output keyboard actions.\n'
            'For collecting dirt, target an intact BROWN SPECKLED DIRT block, not gray stone, grass, or the held shovel. '
            'A drop is a small loose item on the ground, not an intact floor block. '
            'Prioritize loose target drops when visible; otherwise choose an accessible target block. '
            'If no target is visible, say none so the controller looks around instead of walking blindly.\n'
            'Return the CENTER of the selected target in the CURRENT FULL image, pixels x=0..447, y=0..251. '
            'The crosshair is at (224,126). Choose the center of a visible BROWN target, not the crosshair or held tool. '
            'The controller turns toward this point; when centered it holds LEFT mouse to mine a block, '
            'or approaches a drop to pick it up automatically. Right click is NOT pickup. '
            'Attack must continue across decisions until the block breaks; a partially mined block is not automatically stalled.\n'
            f'Actually executed recent actions: {json.dumps(history)}\n'
            f'Recent actions repeated: {repeated}. Use image changes to assess progress, not repetition alone. '
            'If the selected target disappeared, find another visible target rather than reusing stale coordinates.\n'
            'After turning right, a stationary target shifts LEFT in the image; after turning down it shifts UP. '
            'When comparing images, always localize in the LAST image, which is CURRENT.\n'
            'Return a JSON object with exactly four keys. '
            'target: choose ONE word from block, drop, none. '
            'point: two pixel NUMBERS [x,y] if a target is visible; otherwise null. '
            'effect: choose ONE word from progress, stalled, uncertain. '
            'note: a short description of the visible target. '
            'Never copy a list of alternatives as a value. Do not output Markdown or extra keys.'
        )
        content, images = [], []
        for step, image in selected:
            content.extend([{'type':'text','text':f'Full image at step {step}' + (' (CURRENT)' if step==selected[-1][0] else '')}, {'type':'image'}])
            images.append(image)
        attempts = []
        start = time.perf_counter()
        grounding, error = None, None
        for retry in range(2):
            instruction = prompt if retry == 0 else prompt + '\nYour previous output had invalid structure. Return only the required JSON object.'
            messages = [{'role':'user','content':content + [{'type':'text','text':instruction}]}]
            text = self.base.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.base.processor(text=[text], images=images, padding=True, return_tensors='pt').to(self.base.model.device)
            with torch.inference_mode():
                generated = self.base.model.generate(**inputs, do_sample=False, max_new_tokens=160)
            raw = self.base.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            attempts.append({'raw_text':raw,'input_tokens':int(inputs.input_ids.shape[1]),
                             'generated_tokens':int(generated.shape[1]-inputs.input_ids.shape[1]),
                             'image_grid_thw':inputs.image_grid_thw.tolist()})
            try:
                grounding = parse_grounding(raw)
                error = None
                break
            except (ValueError, TypeError) as exc:
                error = str(exc)
        if grounding is None:
            action, phase = Action(), 'invalid_grounding_wait'
        else:
            action, phase = grounding_to_action(grounding)
            self.previous_grounding = grounding
        self.last_metrics = {'harness_phase':phase, 'grounding':grounding, 'grounding_error':error,
                             'grounding_valid':grounding is not None, 'attempts':attempts,
                             'image_count':len(images), 'history_frame_steps':[s for s,_ in selected],
                             'prompt':prompt, 'seconds':time.perf_counter()-start,
                             'input_tokens':attempts[-1]['input_tokens'],
                             'generated_tokens':sum(a['generated_tokens'] for a in attempts)}
        print(f"HARNESS step={value.frame_steps[-1]} phase={phase} target={grounding} action={action.to_text()}",flush=True)
        return action.to_text()
