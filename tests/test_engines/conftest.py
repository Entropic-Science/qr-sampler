"""Fixtures shared by the tests that step vLLM's real scheduler."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A model folder with a config and nothing else: enough to build a scheduler.

    vLLM reads the model's ``config.json`` when it builds its own config; no
    weights, no tokenizer and no network are needed for scheduling.
    """
    folder = tmp_path_factory.mktemp("model")
    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_ctx": 2048,
        "n_embd": 8,
        "n_head": 1,
        "n_layer": 1,
        "n_positions": 2048,
        "vocab_size": 128,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder
