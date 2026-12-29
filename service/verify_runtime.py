"""Verify pinned runtime APIs without loading the LingDT backbone weights."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from sglang.srt.server_args import ATTENTION_BACKEND_CHOICES

if __package__:
    from .verify_sgl_kernel import verify as verify_sgl_kernel
else:
    from verify_sgl_kernel import verify as verify_sgl_kernel


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify(model_dir: Path) -> None:
    verify_sgl_kernel()

    if "torch_native" not in ATTENTION_BACKEND_CHOICES:
        raise RuntimeError("pinned SGLang does not expose the torch_native attention backend")

    config = AutoConfig.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
    )
    if config.model_type != "bailing_moe_v3":
        raise RuntimeError(f"unexpected model type: {config.model_type!r}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
    )
    expected_tokens = {
        "<single_decide>": 157153,
        "<jev_option>": 157156,
        "</jev_option>": 157157,
    }
    for literal, expected_id in expected_tokens.items():
        actual = tokenizer.encode(literal, add_special_tokens=False)
        if actual != [expected_id]:
            raise RuntimeError(
                f"tokenizer maps {literal!r} to {actual}, expected [{expected_id}]"
            )

    model_class = get_class_from_dynamic_module(
        "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
        str(model_dir),
        local_files_only=True,
    )
    if model_class.__name__ != "BailingMoeV3ForCausalLM":
        raise RuntimeError(f"unexpected model class: {model_class!r}")

    head_module = _load_module("_lingdt_verify_head", model_dir / "hf_decision_head.py")
    head = head_module.DecisionHead.from_pretrained(model_dir)
    if head.query.in_features != 1536 or head.query.out_features != 256:
        raise RuntimeError("decision head dimensions do not match the model contract")

    plugin = _load_module("_lingdt_verify_sglang", model_dir / "sglang_decision.py")
    if plugin.EntryClass != [plugin.DecisionLingForCausalLM]:
        raise RuntimeError("SGLang plugin EntryClass is invalid")

    print(
        "runtime contract OK: SGLang kernel, tokenizer, Transformers remote "
        "model, decision head, and SGLang plugin imports",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    verify(args.model_dir.resolve())


if __name__ == "__main__":
    main()
