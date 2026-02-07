"""
Conversation prompt template for Vicuna-style multi-turn chat.

Implements the ADD_COLON_TWO separator style used by Vicuna models,
where system message, user turns, and assistant turns are delimited
with specific separators (single newline after user, </s> after assistant).
"""

import dataclasses
from typing import List, Optional


@dataclasses.dataclass
class Conversation:
    """Manages a Vicuna-style conversation prompt.

    Attributes:
        system: System message prepended to every prompt.
        roles: Tuple of (user_role, assistant_role) display names.
        messages: List of (role, content) tuples.
        sep: Separator after user turns.
        sep2: Separator after assistant turns (end-of-sequence token).
    """

    system: str = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    )
    roles: tuple = ("USER", "ASSISTANT")
    messages: List[list] = dataclasses.field(default_factory=list)
    sep: str = " "
    sep2: str = "</s>"

    def append_message(self, role: str, content: Optional[str]) -> None:
        """Append a message to the conversation history."""
        self.messages.append([role, content])

    def get_prompt(self) -> str:
        """Build the full prompt string from system message and all turns."""
        ret = self.system + self.sep
        for i, (role, message) in enumerate(self.messages):
            if message:
                ret += role + ": " + message
            else:
                ret += role + ":"
            if i < len(self.messages) - 1:
                ret += self.sep if i % 2 == 0 else self.sep2
            elif i % 2 == 1:
                ret += self.sep2
        return ret


def get_default_conversation() -> Conversation:
    """Return a fresh Vicuna conversation template."""
    return Conversation()


def build_conversation_prompt(
    source: list,
    roles_map: dict = None,
) -> str:
    """Convert a ShareGPT-format conversation into a Vicuna prompt string.

    Args:
        source: List of dicts with "from" (human/gpt) and "value" keys.
        roles_map: Optional mapping from source roles to display roles.
            Defaults to {"human": "USER", "gpt": "ASSISTANT"}.

    Returns:
        The full prompt string ready for tokenization.
    """
    conv = get_default_conversation()
    if roles_map is None:
        roles_map = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Skip first message if it is not from the user
    if roles_map.get(source[0]["from"]) != conv.roles[0]:
        source = source[1:]

    conv.messages = []
    for j, sentence in enumerate(source):
        role = roles_map[sentence["from"]]
        assert role == conv.roles[j % 2], (
            f"Conversation roles must alternate. "
            f"Expected {conv.roles[j % 2]}, got {role} at turn {j}."
        )
        conv.append_message(role, sentence["value"])

    return conv.get_prompt()
