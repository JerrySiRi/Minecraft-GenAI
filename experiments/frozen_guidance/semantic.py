"""Explicit alternate action-interface ablation, not native-policy evaluation.

The same frozen VLM chooses a semantic control. A fixed transparent translator
maps it to the existing four-tick executor. No telemetry or image-coordinate
heuristic determines the choice. The translator is shared by baseline/guidance.
"""
import re

from .client import Client, image_part, text_part
from .process_reward import plain

CHOICES = ('TURN_LEFT', 'TURN_RIGHT', 'LOOK_UP', 'LOOK_DOWN', 'ATTACK', 'FORWARD', 'WAIT')
SPELLINGS = list(CHOICES) + ['Turn_LEFT','Turn_RIGHT','Look_UP','Look_DOWN','Attack','Forward','Wait']


def translate(text, degrees=5.):
    note = plain(text)
    match = re.match(r'^(TURN[_ ]LEFT|TURN[_ ]RIGHT|LOOK[_ ]UP|LOOK[_ ]DOWN|ATTACK|FORWARD|WAIT)\b',
                     note, re.I)
    if not match: return None, None
    label = match[1].upper().replace(' ', '_')
    yaw = {'TURN_LEFT': -degrees, 'TURN_RIGHT': degrees}.get(label, 0.)
    pitch = {'LOOK_UP': -degrees, 'LOOK_DOWN': degrees}.get(label, 0.)
    key = {'ATTACK': 'LB', 'FORWARD': 'W'}.get(label, '')
    native = f'<|action_start|>{yaw/.192:.8f} {pitch/.108:.8f} 0 ; ' + ' ; '.join([key]*6) + '<|action_end|>'
    return label, native


class SemanticClient(Client):
    policy_interface = 'constrained_semantic_control_fixed_5_degree_translation_ablation'

    def act(self, task, images, executed=(), guidance='', role='user', feedback=False,
            frame_steps=(), **kwargs):
        if kwargs.get('prefill'): raise ValueError('Native assistant prefill does not apply to semantic controls')
        kwargs.pop('prefill', None)
        system = 'Choose one short Minecraft control grounded in the screenshot.'
        guide = '\nFrozen task guidance:\n' + guidance if guidance else ''
        if role == 'system': system += guide
        elif role != 'user': raise ValueError('Invalid guidance role')
        text = 'Task: ' + task + (guide if role == 'user' else '')
        if executed:
            import json
            text += '\nPreviously executed controls: ' + json.dumps(list(executed))
        text += ('\nChoose the next control based on the current image. Choices: ' + ', '.join(CHOICES) +
                 '. Turning changes camera direction by 5 degrees over 4 ticks; ATTACK keeps the current aim. '
                 'The crosshair is at the exact image center. Begin with exactly one choice, then give one '
                 'short sentence of visual evidence. Do not emit native action tokens.')
        content = []
        for i, im in enumerate(images):
            if frame_steps: content.append(text_part(f'Observation tick {frame_steps[i]}:'))
            content.append(image_part(im))
        content.append(text_part(text))
        raw = self.call([{'role':'system', 'content':[text_part(system)]},
                         {'role':'user', 'content':content}], choices=SPELLINGS,
                        prefill='<think>\n\n</think>\n\n', **kwargs)
        label, native = translate(raw['text'])
        raw['generated_text'] = raw['text']
        raw['semantic_choice'] = label
        raw['policy_interface'] = self.policy_interface
        if native:
            raw['text'] = native
        else:
            raw['text'] = 'INVALID_SEMANTIC_CONTROL'
        # Invalid choices remain invalid and consume wait ticks in native.decode.
        return raw
