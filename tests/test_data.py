"""Tests for data loading and conversation processing."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.conversation import (
    Conversation,
    get_default_conversation,
    build_conversation_prompt,
)


class TestConversation:
    def test_default_conversation_has_vicuna_system_prompt(self):
        conv = get_default_conversation()
        assert "curious user" in conv.system
        assert "artificial intelligence assistant" in conv.system

    def test_default_roles(self):
        conv = get_default_conversation()
        assert conv.roles == ("USER", "ASSISTANT")

    def test_single_turn_prompt(self):
        conv = get_default_conversation()
        conv.append_message("USER", "Hello")
        conv.append_message("ASSISTANT", "Hi there!")
        prompt = conv.get_prompt()
        assert "USER: Hello" in prompt
        assert "ASSISTANT: Hi there!" in prompt
        assert prompt.endswith("</s>")

    def test_multi_turn_prompt(self):
        conv = get_default_conversation()
        conv.append_message("USER", "Question 1")
        conv.append_message("ASSISTANT", "Answer 1")
        conv.append_message("USER", "Question 2")
        conv.append_message("ASSISTANT", "Answer 2")
        prompt = conv.get_prompt()
        assert "Question 1" in prompt
        assert "Answer 1" in prompt
        assert "Question 2" in prompt
        assert "Answer 2" in prompt


class TestBuildConversationPrompt:
    def test_sharegpt_format(self):
        source = [
            {"from": "human", "value": "What is Python?"},
            {"from": "gpt", "value": "Python is a programming language."},
        ]
        prompt = build_conversation_prompt(source)
        assert "USER: What is Python?" in prompt
        assert "ASSISTANT: Python is a programming language." in prompt

    def test_skips_non_human_first_message(self):
        source = [
            {"from": "gpt", "value": "I start the conversation."},
            {"from": "human", "value": "Hello"},
            {"from": "gpt", "value": "Hi!"},
        ]
        prompt = build_conversation_prompt(source)
        assert "I start the conversation" not in prompt
        assert "USER: Hello" in prompt


class TestDummyData:
    def test_dummy_data_loads(self):
        data_path = Path(__file__).resolve().parent.parent / "data" / "dummy_conversation.json"
        with open(data_path) as f:
            data = json.load(f)
        assert len(data) >= 1
        assert "conversations" in data[0]
        assert data[0]["conversations"][0]["from"] in ("human", "gpt")

    def test_dummy_data_alternating_roles(self):
        data_path = Path(__file__).resolve().parent.parent / "data" / "dummy_conversation.json"
        with open(data_path) as f:
            data = json.load(f)
        for item in data:
            convs = item["conversations"]
            for i, turn in enumerate(convs):
                expected = "human" if i % 2 == 0 else "gpt"
                assert turn["from"] == expected, (
                    f"Turn {i} in {item['id']} should be {expected}, got {turn['from']}"
                )
