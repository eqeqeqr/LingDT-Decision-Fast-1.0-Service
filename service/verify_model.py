"""Fast structural verification for the local LingDT repository."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_WEIGHTS = {
    "model-00001-of-00004.safetensors": (
        4_000_067_096,
        "83a7f3af0e9ddc6d4f4e149ef17d5c9afb7ad9ea0e02471f65009e059c7e5a5c",
    ),
    "model-00002-of-00004.safetensors": (
        3_999_228_160,
        "fd1eaf9ebc852c21c32ced37c19e4a8b2464b8fbf4c006a02807c7d10670483e",
    ),
    "model-00003-of-00004.safetensors": (
        3_998_825_664,
        "58eaf8a694a22a0acfddc546062c54da0e0c6f496e1065d238401cceb81584cc",
    ),
    "model-00004-of-00004.safetensors": (
        3_789_882_680,
        "4d045ee987e806312533e93a2ce7c7f198a07f32920d960cbfa9f7912b9e402d",
    ),
    "decision_head.safetensors": (
        3_148_088,
        "c8e37ce9a2cf0b4e61a0d42700d09afed63e8e97187bb3f8a190fca275f3736f",
    ),
    "span_head.safetensors": (
        3_151_316,
        "fe29bc7952ba27f4c3cead06d9821590f424ccee35c6f062abf6efdbd0dd71a7",
    ),
}
REQUIRED_FILES = (
    "config.json",
    "configuration_bailing_moe_v3.py",
    "modeling_bailing_moe_v3.py",
    "model.safetensors.index.json",
    "decision_head.json",
    "encoding_contract.json",
    "hf_decision_head.py",
    "sglang_decision.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)
CONTROL_LITERALS = {
    "single_decide": "<single_decide>",
    "slot_decide": "<slot_decide>",
    "jev_option": "<jev_option>",
    "jev_option_close": "</jev_option>",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(model_dir: Path) -> None:
    errors: list[str] = []
    for name in REQUIRED_FILES:
        path = model_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty file: {name}")

    for name, (expected_size, expected_hash) in EXPECTED_WEIGHTS.items():
        path = model_dir / name
        if not path.is_file():
            errors.append(f"missing weight file: {name}")
        elif path.stat().st_size != expected_size:
            errors.append(
                f"wrong size for {name}: {path.stat().st_size}, expected {expected_size}"
            )
        elif _sha256(path) != expected_hash:
            errors.append(f"SHA-256 mismatch for {name}")

    config_path = model_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") != "bailing_moe_v3":
            errors.append(f"unexpected model_type: {config.get('model_type')!r}")
        if config.get("dtype") != "bfloat16":
            errors.append(f"unexpected model dtype: {config.get('dtype')!r}")

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        referenced = set(index.get("weight_map", {}).values())
        expected_shards = {
            name for name in EXPECTED_WEIGHTS if name.startswith("model-")
        }
        if referenced != expected_shards:
            errors.append(
                f"weight index references {sorted(referenced)}, expected {sorted(expected_shards)}"
            )

    contract_path = model_dir / "encoding_contract.json"
    tokenizer_path = model_dir / "tokenizer.json"
    head_path = model_dir / "decision_head.json"
    if contract_path.is_file():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        for name, expected_hash in contract.get("tokenizer_files", {}).items():
            path = model_dir / name
            if not path.is_file():
                errors.append(f"encoding contract references missing file: {name}")
            elif _sha256(path) != expected_hash:
                # Git for Windows may materialize text files as CRLF while the
                # official contract records the repository's LF blob hash.
                normalized = path.read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(normalized).hexdigest() != expected_hash:
                    errors.append(f"encoding contract SHA-256 mismatch for {name}")

        control_ids = contract.get("control_ids", {})
        if tokenizer_path.is_file():
            tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            added_tokens = {
                item.get("content"): item.get("id")
                for item in tokenizer.get("added_tokens", [])
            }
            for key, literal in CONTROL_LITERALS.items():
                expected_id = control_ids.get(key)
                actual_id = added_tokens.get(literal)
                if actual_id != expected_id:
                    errors.append(
                        f"tokenizer maps {literal!r} to {actual_id!r}, expected {expected_id!r}"
                    )

        if head_path.is_file():
            head = json.loads(head_path.read_text(encoding="utf-8"))
            if head.get("control_ids") != control_ids:
                errors.append("decision_head.json control ids differ from encoding_contract.json")

    if errors:
        raise SystemExit("model verification failed:\n- " + "\n- ".join(errors))
    total = sum((model_dir / name).stat().st_size for name in EXPECTED_WEIGHTS)
    print(
        f"model verification OK: {len(EXPECTED_WEIGHTS)} weight files, "
        f"{total} bytes, SHA-256 and tokenizer contract verified",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    verify(args.model_dir.resolve())


if __name__ == "__main__":
    main()
