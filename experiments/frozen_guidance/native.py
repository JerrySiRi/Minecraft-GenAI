"""Native action decoding, with explicit invalid-output accounting.

GameScaling follows THUSI-Lab/GameScaling's 6->4 resampling and per-axis
mouse conversion. JARVIS uses its original 21-bin mu-law camera vocabulary.
No conversion to the old five-angle effect-control vocabulary is performed.
"""
from dataclasses import dataclass, field
import math
import re

KEYS = dict(zip(['W', 'S', 'A', 'D', 'Shift', 'Ctrl', 'Space', 'E', 'Q', 'LB', 'RB'],
                ['forward', 'back', 'left', 'right', 'sneak', 'sprint', 'jump', 'inventory', 'drop', 'attack', 'use']))
KEYS.update({k: f'hotbar.{i}' for i, k in enumerate(
    ['one','two','three','four','five','six','seven','eight','nine'], 1)})


def noop():
    return {**dict.fromkeys(KEYS.values(), 0), 'camera': [0.0, 0.0]}


@dataclass
class Decoded:
    ticks: list[dict] = field(default_factory=lambda: [noop() for _ in range(4)])
    valid: bool = False
    error: str | None = None
    feedback: str = ''
    dropped_keys: list[str] = field(default_factory=list)


def gamescaling(text):
    feedback = ''
    if '</think>' in text:
        head, _, text = text.rpartition('</think>')
        feedback = head.split('<think>')[-1].strip()
    elif '<think>' in text:
        return Decoded(error='unclosed_thinking')
    text = text.replace('<|im_end|>', '').strip()
    match = re.fullmatch(r'<\|action_start\|>(.*?)<\|action_end\|>', text, re.S)
    if not match:
        return Decoded(error='missing_or_extra_action_text', feedback=feedback)
    parts = match[1].split(';')
    if len(parts) != 7:
        return Decoded(error='expected_six_key_groups', feedback=feedback)
    try:
        xyz = [float(v) for v in parts[0].split()]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError
        x, y, scroll = xyz
        if abs(x) > 1000 or abs(y) > 1000 or abs(scroll) > 5:
            raise ValueError
    except ValueError:
        return Decoded(error='invalid_mouse', feedback=feedback)
    # Official Minecraft adapter discards scroll. Record it instead of hiding it.
    dropped = ['scroll'] if scroll else []
    groups = [g.split() for g in parts[1:]]
    if any(len(g) > 4 for g in groups):
        return Decoded(error='too_many_keys', feedback=feedback)
    ticks = []
    for i in range(4):
        action = noop()
        action['camera'] = [y * .108 / 4, x * .192 / 4]
        for group in groups[round(i*6/4):round((i+1)*6/4)]:
            for key in group:
                if key in KEYS:
                    action[KEYS[key]] = 1
                else:
                    dropped.append(key)
        ticks.append(action)
    return Decoded(ticks, True, feedback=feedback, dropped_keys=sorted(set(dropped)))


def jarvis(text):
    # Original tag_token(): reserved 178=start, 179=end. Read the first chunk.
    match = re.search(r'<\|reserved_special_token_178\|>(.*?)<\|reserved_special_token_179\|>', text, re.S)
    if not match:
        return Decoded(error='missing_jarvis_action_tags')
    tokens = [int(v) for v in re.findall(r'<\|reserved_special_token_(\d+)\|>', match[1])]
    if re.sub(r'<\|reserved_special_token_\d+\|>', '', match[1]).strip():
        return Decoded(error='non_action_content')
    action = noop()
    for t in tokens:
        if 181 <= t <= 189:
            action[f'hotbar.{t-180}'] = 1
        elif t in {191,192,194,195,197,198,200,202,204,206,177}:
            action[{191:'forward',192:'back',194:'left',195:'right',197:'sprint',198:'sneak',
                    200:'use',202:'drop',204:'attack',206:'jump',177:'inventory'}[t]] = 1
        elif 209 <= t <= 250:
            axis, bin_value = (0, t-209) if t < 230 else (1,t-230)
            value = bin_value - 10
            action['camera'][axis] = math.copysign((21**(abs(value)/10)-1)/2, value)
        elif t not in {176,180,190,193,196,199,201,203,205,207,208}:
            return Decoded(error=f'unknown_jarvis_token_{t}')
    # Four-tick experimental interface: keep buttons, conserve camera total.
    ticks = [{**action, 'camera':[v/4 for v in action['camera']]} for _ in range(4)]
    for tick in ticks[1:]:
        for i in range(1,10):
            tick[f'hotbar.{i}'] = 0
    return Decoded(ticks, True)


def decode(model, text):
    return gamescaling(text) if model == 'gamescaling' else jarvis(text)
