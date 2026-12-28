"""What the phone line says on its own, and the requests it handles without the engine.

Every phrase here is fixed text. Intent matching is anchored on the whole utterance, so a
question that merely mentions an agent or a greeting still reaches the engine.
"""

import re
from typing import Literal

HELLO_PROMPT = "Hello. Ask me a question about your documents."
GOODBYE_PROMPT = "Thank you for calling. Goodbye."
NO_TRANSFER_PROMPT = (
    "I can't transfer you to a person from this line. You can ask me about your documents."
)
NOTHING_TO_REPEAT_PROMPT = "I haven't answered anything yet. What would you like to know?"
NOTHING_MORE_PROMPT = "There is nothing more to read. What else would you like to know?"
STILL_WORKING_PROMPT = "I'm still working on that."
FILLER_PROMPT = "One moment."
STILL_THERE_PROMPT = "Are you still there?"
SILENCE_GOODBYE_PROMPT = "I haven't heard anything, so I'll end the call. Goodbye."
CALL_LIMIT_PROMPT = "We've reached the time limit for this call. Please call again. Goodbye."
UNAVAILABLE_PROMPT = (
    "I'm sorry, I can't continue this call right now. Please try again later. Goodbye."
)
CALL_ENDED_PROMPT = "Goodbye."
TRANSFER_PROMPT = "Transferring you to a person now."

Intent = Literal["question", "greeting", "goodbye", "agent", "repeat", "continue", "stop"]

_AGENT = r"(?:human|person|real person|agent|representative|operator|someone)"
_PATTERNS: tuple[tuple[Intent, str], ...] = (
    (
        "greeting",
        r"(?:(?:hello|hi|hey)(?: there)?|good (?:morning|afternoon|evening)"
        r"|are you (?:still )?there|can you hear me)(?: (?:hello|hi))*",
    ),
    (
        "goodbye",
        r"(?:(?:ok|okay|no|alright) )?(?:(?:thank you|thanks)(?: very much| so much)? )?"
        r"(?:(?:that s|that is) (?:all|it|everything)(?: thank you| thanks)?(?: |$))?"
        r"(?:(?:good ?bye|bye(?: bye)?|hang up|end (?:the )?call)(?: now)?)?",
    ),
    (
        "agent",
        r"(?:(?:can|could|may) i |i (?:want|need|would like|d like) (?:to )?|please |let me )?"
        r"(?:(?:speak|talk)(?: to| with)|transfer me(?: to)?|connect me(?: to| with)?|get me)? ?"
        rf"(?:a |an |the )?(?:human |live |real )?{_AGENT}(?: agent)?(?: please)?",
    ),
    (
        "repeat",
        r"(?:(?:can|could|would) you )?(?:please )?"
        r"(?:repeat(?: that| it)?|say (?:that|it) again|come again|pardon(?: me)?)(?: please)?",
    ),
    ("continue", r"(?:please )?(?:continue|go on|more|tell me more|keep going)(?: please)?"),
    ("stop", r"(?:please )?(?:stop|wait|hold on|one moment|just a moment)(?: please)?"),
)
_COMPILED = tuple((intent, re.compile(pattern)) for intent, pattern in _PATTERNS)


def classify(utterance: str) -> Intent:
    normalized = " ".join(re.sub(r"[^\w\s]", " ", utterance.lower()).split())
    # "thank you" alone is left as noise; a goodbye needs a farewell or "that's all".
    for intent, pattern in _COMPILED:
        if pattern.fullmatch(normalized):
            if intent == "goodbye" and not re.search(r"bye|that|hang up|end", normalized):
                continue
            return intent
    return "question"
