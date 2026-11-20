"""Visual target selection and bounded keyboard/mouse control for frozen Qwen."""

import json
import math

from dataclasses import asdict

from ..contracts import Action, ParsedOutput


INTENTS = {"mine", "pickup", "approach", "place", "search", "wait"}
EQUIP = {f"equip_{slot}" for slot in range(1, 10)}


def parse_grounding(text, *, model_output=False):
    """Validate a model decision (0..1000 coordinates) or a legacy pixel record."""
    cleaned = text.strip()
    if cleaned.startswith('```') and cleaned.endswith('```'):
        cleaned = '\n'.join(cleaned.splitlines()[1:-1])
    value = json.loads(cleaned)
    fields = {'target', 'point', 'effect', 'note'}
    if model_output:
        fields.add('intent')
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f'Expected fields {sorted(fields)}')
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
        limits = (1000, 1000) if model_output else (447, 251)
        for component, limit in zip(point, limits):
            if type(component) not in (int, float) or not math.isfinite(component) or not 0 <= component <= limit:
                raise ValueError('Point outside the full image')
        if model_output:
            value['point'] = [round(point[0] * 447 / 1000), round(point[1] * 251 / 1000)]
    if model_output:
        intent = value['intent']
        if not isinstance(intent, str) or intent not in INTENTS | EQUIP:
            raise ValueError('Unknown intent')
        allowed = {'mine': ('block',), 'place': ('block',), 'pickup': ('drop',),
                   'approach': ('block', 'drop'), 'search': ('none',)}
        if intent in allowed and value['target'] not in allowed[intent]:
            raise ValueError('Intent and target disagree')
    return value


def grounding_to_action(grounding):
    target = grounding['target']
    intent = grounding.get('intent') or {'none': 'search', 'drop': 'pickup', 'block': 'mine'}[target]
    if intent == 'wait':
        return Action(), 'wait'
    if intent in EQUIP:
        return Action(hotbar=int(intent[-1])), 'equip'
    if intent == 'search':
        return Action(yaw=20), 'search'
    x, y = grounding['point']
    # Minecraft's 70-degree vertical FOV projects the full 448 x 252 view.
    focal = 126 / math.tan(math.radians(35))

    def quantize(offset):
        angle = math.degrees(math.atan(offset / focal))
        if abs(angle) <= 3:
            return 0
        return (1 if angle > 0 else -1) * min((5, 20), key=lambda v: abs(abs(angle) - v))

    pitch, yaw = quantize(y - 126), quantize(x - 224)
    # Walking into a nearby drop collects it, even when the item is below the crosshair.
    if intent in ('pickup', 'approach') and abs(yaw) <= 5:
        return Action(move='forward', pitch=pitch, yaw=yaw), intent
    if pitch or yaw:
        return Action(pitch=pitch, yaw=yaw), 'aim'
    if intent == 'mine':
        return Action(attack=True), 'mine'
    if intent == 'place':
        return Action(use=True), 'place'
    return Action(move='forward'), intent


SYSTEM_PROMPT = (
    "You play Minecraft using first-person RGB observations and a bounded keyboard/mouse controller. "
    "Use the user's objective and the newest image to choose one short intent. Earlier images show "
    "the effects of controls already executed. The center crosshair is your aim, not a default answer. "
    "Judge the previous action using visible change; if evidence is missing use uncertain. "
    "Growing cracks support continuing to mine. A broken block and a collected drop are distinct. "
    "Report one short sentence of observable evidence in note. "
    "Return only one JSON object with keys note, effect, intent, target, point. "
    "effect: progress, stalled, or uncertain. intent: mine, pickup, approach, place, search, wait, "
    "or equip_1 through equip_9. target: block for mine/place, drop for pickup, block or drop "
    "for approach, none for search. A drop is a small loose item. "
    "point: center of ONE chosen target in the newest full image, [x,y] scaled from 0 to 1000 "
    "left to right and top to bottom. Use null when there is no target. Exclude the HUD and held tool. "
    "The controller aims first, then mines, moves forward to approach or pick up, or places against a block. "
    "Re-localize after turns. If repeated attempts visibly fail, reassess the target, reach and tool."
)


def grounded_messages(value, previous):
    history = value.window_actions or [r for r, valid in zip(value.previous_actions, value.action_valid) if valid]
    # Reinsert only compact past predictions. Coordinates become stale after camera motion.
    past = {k: previous[k] for k in ('intent', 'effect', 'note')} if previous else None
    context = {'task': value.task_text, 'current_step': value.frame_steps[-1],
               'last_prediction': past, 'executed': [asdict(record) for record in history]}
    content = [{'type': 'text', 'text': json.dumps(context, separators=(',', ':'))}]
    frames, steps = [], []
    for image, step, valid in zip(value.images, value.frame_steps, value.frame_valid):
        if valid:
            frames.append(image)
            steps.append(step)
            label = f'Frame {step}' + (' (CURRENT)' if step == value.frame_steps[-1] else '')
            content.extend([{'type': 'text', 'text': label}, {'type': 'image'}])
    content.append({'type': 'text', 'text': 'Assess the last executed action and select your next target in CURRENT.'})
    return frames, steps, [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content}]


class VisualHarnessPolicy:
    def __init__(self, base_policy, *, native_thinking=False, constrain=False):
        self.base = base_policy
        self.native_thinking = native_thinking
        if native_thinking and base_policy.model.config.model_type != 'qwen3_5':
            raise ValueError('Native thinking requires a Qwen3.5 checkpoint')
        self.vocabulary = None
        if constrain:
            from llguidance.hf import from_tokenizer
            vocab_size = base_policy.model.get_output_embeddings().weight.shape[0]
            self.vocabulary = from_tokenizer(base_policy.processor.tokenizer, n_vocab=vocab_size)
        self.metadata = {**base_policy.metadata, 'constrained_decoding': constrain, 'strategy': 'grounded',
                         'experiment': 'frozen_visual_skill_controller', 'max_format_retries': 0,
                         'coordinate_system': 'normalized 0..1000 to full-frame 448x252',
                         'vertical_fov_degrees': 70, 'enable_thinking': native_thinking, 'prompt_version': 'grounded-roles-v1'}
        self.last_metrics = {}

    def predict(self, value):
        current_step = value.frame_steps[-1]
        previous = self.last_metrics.get('grounding') if current_step else None
        frames, steps, messages = grounded_messages(value, previous)
        raw = self.base.generate(frames, messages, native_thinking=self.native_thinking, vocabulary=self.vocabulary)
        grounding = None
        try:
            grounding = parse_grounding(raw, model_output=True)
            action, phase = grounding_to_action(grounding)
            result = ParsedOutput(raw, action, grounding['effect'])
        except ValueError as exc:
            phase = 'invalid_grounding_wait'
            result = ParsedOutput(raw, Action(), error='reasoning_budget_exhausted' if self.base.last_metrics.get('reasoning_complete') is False else str(exc))
        self.last_metrics = {**self.base.last_metrics, 'harness_phase': phase, 'grounding': grounding,
                             'grounding_error': result.error, 'grounding_valid': result.valid,
                             'image_count': len(frames), 'history_frame_steps': steps,
                             'messages': messages, 'model_calls': 1}
        return result
