"""Grammar for a grounded decision, applied only to the final assistant message."""

import numpy as np
from llguidance import LLMatcher


def decision_grammar():
    number = r'(0|[1-9][0-9]{0,2}|1000)'
    point = r'\[' + number + ',' + number + r'\]'
    choices = (
        ('(mine|place)', 'block', point),
        ('pickup', 'drop', point),
        ('approach', '(block|drop)', point),
        ('(wait|search|equip_[1-9])', 'none', 'null'),
    )
    intents = '|'.join(f'"{intent}","target":"{target}","point":{xy}' for intent, target, xy in choices)
    evidence = r'\{"note":"[^"\\\x00-\x1f]{1,128}"'
    return LLMatcher.grammar_from_regex(evidence + ',"effect":"(progress|stalled|uncertain)","intent":(' + intents + r')\}')


class GroundedLogitsProcessor:
    """Track one greedy completion and pass through the optional native thinking phase."""
    def __init__(self, vocabulary, prompt_length, think_end=None):
        self.matcher = LLMatcher(vocabulary, decision_grammar())
        self.prompt_length = prompt_length
        self.think_end = think_end
        self.started = False

    def __call__(self, input_ids, scores):
        import torch
        if not self.started:
            if self.think_end is not None:
                if input_ids.shape[1] == self.prompt_length or input_ids[0, -1].item() != self.think_end:
                    return scores
            self.started = True
        else:
            self.matcher.consume_token(input_ids[0, -1].item())
        if self.matcher.is_error():
            raise RuntimeError(self.matcher.get_error())
        bits = np.frombuffer(self.matcher.compute_bitmask(), dtype=np.uint8)
        allowed = np.unpackbits(bits, bitorder='little')[:scores.shape[1]]
        return scores.masked_fill(torch.from_numpy(allowed == 0).to(scores.device), -float('inf'))
