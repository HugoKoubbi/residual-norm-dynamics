"""Model names and defaults of prenorm-inference."""

import pytest
import torch

from prenorm_probe.inference import pick_dtype, resolve_model

MODELS = {"openai-community/gpt2": {}, "openai-community/gpt2-medium": {}, "Qwen/Qwen3-1.7B-Base": {},
          "Qwen/Qwen3.5-2B-Base": {}}


def test_resolve_model_by_id_name_or_unique_part():
    assert resolve_model("Qwen/Qwen3-1.7B-Base", MODELS) == "Qwen/Qwen3-1.7B-Base"
    assert resolve_model("gpt2", MODELS) == "openai-community/gpt2"              # exact name wins over substrings
    assert resolve_model("qwen3-1.7b", MODELS) == "Qwen/Qwen3-1.7B-Base"
    with pytest.raises(SystemExit):
        resolve_model("qwen", MODELS)                                            # ambiguous
    with pytest.raises(SystemExit):
        resolve_model("llama", MODELS)                                           # absent


def test_auto_dtype_is_bfloat16_on_a_gpu_and_float32_on_the_cpu():
    assert pick_dtype("auto", torch.device("cpu")) == "float32"
    assert pick_dtype("auto", torch.device("mps")) == "bfloat16"
    assert pick_dtype("float16", torch.device("cpu")) == "float16"
