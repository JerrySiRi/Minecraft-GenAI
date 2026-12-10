"""GameScaling next-action writer format, shared by SFT, saved evaluation and deployment."""

from dataclasses import dataclass
import re

MODES = ("guide", "evidence")
DEFAULT_RESPONSE_TOKENS = 192
EOT = "<|im_end|>"
GUIDE_REQUEST = (
    "Revise only the next-action rule for the player at the current source view. "
    "Use the visible consequences of the supplied controls to decide what to do or watch for. "
    "Give a short instruction that the player can use without seeing any exploration. "
    "Turn useful findings into an action or a visible condition for changing it. "
    "If the evidence is inconclusive, say what to check. Keep prior advice when it still fits. "
    "Do not recount a trial or speak as though a possible future has happened to this player. "
    "Use at most 45 words of plain English. No trial IDs, timestamps, tick numbers, coordinates, or game-control tokens."
)
EVIDENCE_REQUEST = (
    "Inside the open <think> block, give one or two short factual observations about the supplied evidence. "
    "If the outcomes are unclear or similar, say so. Close </think>, then write only the player-facing rule."
)
CLOCK_REFERENCE = re.compile(
    r"(?<![a-z])ticks?(?![a-z])|\bt\s*(?:[=:#±+−-]\s*)?\d+\b|"
    r"\b(?:frame|step)\s*[#:=-]?\s*\d+\b|\b\d+(?:st|nd|rd|th)?[ -]+frames?\b|"
    r"\b\d{1,2}:\d{2}\b",
    re.I,
)
NARRATION = re.compile(
    r"\b(?:trials?|trajector(?:y|ies)|rollouts?|continuations?|endpoints?|replays?|simulations?|"
    r"experiments?|in (?:one|both|either|each|the) attempts?|observed (?:swing|strike|attempt|outcome)|"
    r"tested (?:path|block|route)|(?:one|both|the other|the first|the second|in a) branch(?:es)?|branch [ab12])\b",
    re.I,
)
WRAPPER = re.compile(r"<\s*/?\s*think\b|<\|", re.I)
MARKUP = re.compile(r"<\s*/?\s*[a-zA-Z_][^<>]*>")
CONTROL_ONLY = re.compile(r"(?:\b(?:space|[wasd]|lb|rb|shift|ctrl|\d+)\b[\s,;+]*)+", re.I)


def valid_guide(text):
    if not isinstance(text, str) or not 0 < len(text.split()) <= 45:
        return False
    return not (
        WRAPPER.search(text)
        or MARKUP.search(text)
        or CONTROL_ONLY.fullmatch(text.strip())
        or CLOCK_REFERENCE.search(text)
        or NARRATION.search(text)
        or re.search(r"\b(?:LB|RB|timestamps?)\b", text, re.I)
    )


@dataclass(frozen=True)
class WriterFormat:
    mode: str = "evidence"
    max_new_tokens: int = DEFAULT_RESPONSE_TOKENS

    def __post_init__(self):
        if self.mode not in MODES or type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("Expected a writer mode and a positive response-token budget")

    @property
    def prefill(self):
        return "<think>\n" if self.mode == "evidence" else "<think>\n\n</think>\n\n"

    @property
    def instruction(self):
        ending = EVIDENCE_REQUEST if self.mode == "evidence" else "Output only the rule."
        return GUIDE_REQUEST + " " + ending

    def messages(self, messages):
        # Only the last user instruction changes. Preserve every branch, image and control.
        last = messages[-1]
        if last["role"] != "user" or last["content"][-1]["type"] != "text":
            raise ValueError("Writer input must end in a user instruction")
        content = [*last["content"][:-1], {"type": "text", "text": self.instruction}]
        return [*messages[:-1], {**last, "content": content}]

    def request_options(self):
        return dict(
            thinking=self.mode == "evidence",
            prefill=self.prefill,
            max_new_tokens=self.max_new_tokens,
            temperature=0,
        )

    def completion(self, guide, evidence=None):
        if not valid_guide(guide):
            raise ValueError("Invalid player-facing guide")
        if self.mode == "guide":
            return guide.strip() + EOT
        if not isinstance(evidence, str) or not evidence.strip() or WRAPPER.search(evidence):
            raise ValueError("Missing or malformed evidence summary")
        return evidence.strip() + "\n</think>\n\n" + guide.strip() + EOT

    def parse(self, generated):
        """Read generated tokens only, never the prefilled prompt. Require a native end token."""
        if not isinstance(generated, str) or not generated.endswith(EOT):
            return None
        body = generated.removesuffix(EOT)
        evidence = ""
        if self.mode == "evidence":
            evidence, separator, body = body.partition("</think>")
            evidence = evidence.strip()
            if not separator or not evidence or WRAPPER.search(evidence):
                return None
        guide = body.strip()
        return (evidence, guide) if valid_guide(guide) else None
