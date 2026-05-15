"""Initialize an eGPT model from a size preset and push to HuggingFace Hub.

Saves: config.json, model.safetensors, tokenizer files, configuration_egpt.py, modeling_egpt.py.
Pushes to: LLMsHub/eGPT-{size}-untrained

Usage:
    python scripts/init_model.py --size 100M
    python scripts/init_model.py --size 500M --tokenizer google/byt5-small
    python scripts/init_model.py --size 1B --output-dir model_zoo/eGPT-1B-untrained --no-push
    python scripts/init_model.py --size all                 # init and push all sizes
"""

import argparse
import json
import math
import shutil
from pathlib import Path

from safetensors.torch import save_file
from transformers import AutoTokenizer

from eGPT.hub import eGPTConfig, eGPTForCausalLM

HUB_ORG = "LLMsHub"
HUB_FILES_DIR = Path(__file__).parent.parent / "eGPT" / "hub"

# head_dim = dim // n_heads must be an integer (power of 2), and n_heads % n_kv_heads == 0
# actual param counts (vocab=256, byt5-small):
#   100M → 94.9M   500M → 542M   1B → 1.13B   3B → 3.22B   7B → 7.09B
MODEL_CONFIGS = {
    "100M": dict(dim=1024, n_layers=8,  n_heads=8,  n_kv_heads=4),  # head_dim=128
    "500M": dict(dim=2048, n_layers=12, n_heads=16, n_kv_heads=4),  # head_dim=128
    "1B":   dict(dim=2048, n_layers=24, n_heads=16, n_kv_heads=8),  # head_dim=128
    "3B":   dict(dim=3072, n_layers=32, n_heads=24, n_kv_heads=8),  # head_dim=128
    "7B":   dict(dim=4096, n_layers=40, n_heads=32, n_kv_heads=8),  # head_dim=128
}


def model_name(size: str) -> str:
    return f"eGPT-{size}-untrained"


def repo_id(size: str) -> str:
    return f"{HUB_ORG}/{model_name(size)}"


def param_count(model) -> str:
    n = sum(p.numel() for p in model.parameters())
    return f"{n/1e9:.2f}B" if n >= 1e9 else f"{n/1e6:.1f}M"


def build_model_card(size: str, cfg: eGPTConfig, tok_name: str, n_params: str) -> str:
    ffn_hidden = cfg.multiple_of * math.ceil(
        int(cfg.dim * cfg.ffn_multiplier * 2 / 3) / cfg.multiple_of
    )
    return f"""---
language: en
tags:
  - egpt
  - llama-architecture
  - decoder-only
  - untrained
license: mit
---

# {model_name(size)}

Randomly initialized eGPT decoder-only model ({n_params} parameters). **Not trained.**

## Architecture

| Field | Value |
|---|---|
| Parameters | {n_params} |
| Layers | {cfg.n_layers} |
| Dim | {cfg.dim} |
| Heads (Q) | {cfg.n_heads} |
| Heads (KV) | {cfg.n_kv_heads} |
| Head dim | {cfg.dim // cfg.n_heads} |
| FFN hidden | {ffn_hidden} |
| Max seq len | {cfg.max_seq_len} |
| Vocab size | {cfg.vocab_size} |
| Tokenizer | `{tok_name}` |

## Loading

```python
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

tok   = AutoTokenizer.from_pretrained("{repo_id(size)}", trust_remote_code=True)
cfg   = AutoConfig.from_pretrained("{repo_id(size)}", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("{repo_id(size)}", trust_remote_code=True)
```
"""


def init_and_save(size: str, tokenizer_name: str, output_dir: Path, push: bool):
    name = model_name(size)
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    # tokenizer — downloads config/vocab files only, zero model weights
    print(f"loading tokenizer: {tokenizer_name}")
    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    # model — randomly initialized from scratch, no pretrained weights
    overrides = MODEL_CONFIGS[size]
    assert overrides["dim"] % overrides["n_heads"] == 0, \
        f"dim={overrides['dim']} must be divisible by n_heads={overrides['n_heads']}"
    assert overrides["n_heads"] % overrides["n_kv_heads"] == 0, \
        f"n_heads={overrides['n_heads']} must be divisible by n_kv_heads={overrides['n_kv_heads']}"

    cfg = eGPTConfig(**overrides, vocab_size=tok.vocab_size)
    print(f"initializing model  vocab={cfg.vocab_size}  head_dim={cfg.dim // cfg.n_heads}")
    model = eGPTForCausalLM(cfg)
    n_params = param_count(model)
    print(f"params: {n_params}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # config.json — HF-standard format with model_type and auto_map for trust_remote_code
    config_dict = {
        "model_type": "egpt",
        "architectures": ["eGPTForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_egpt.eGPTConfig",
            "AutoModelForCausalLM": "modeling_egpt.eGPTForCausalLM",
        },
        "vocab_size": cfg.vocab_size,
        "dim": cfg.dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "ffn_multiplier": cfg.ffn_multiplier,
        "multiple_of": cfg.multiple_of,
        "max_seq_len": cfg.max_seq_len,
        "norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta,
        "weight_tying": cfg.weight_tying,
    }
    (output_dir / "config.json").write_text(json.dumps(config_dict, indent=2))

    # model weights
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(output_dir / "model.safetensors"))

    # model class files — required by trust_remote_code
    shutil.copy(HUB_FILES_DIR / "configuration_egpt.py", output_dir / "configuration_egpt.py")
    shutil.copy(HUB_FILES_DIR / "modeling_egpt.py",      output_dir / "modeling_egpt.py")

    # tokenizer — patch for cross-version compatibility
    tok.save_pretrained(str(output_dir))
    tok_cfg_path = output_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text())
        tok_cfg.pop("auto_map", None)
        if isinstance(tok_cfg.get("extra_special_tokens"), list):
            tok_cfg["extra_special_tokens"] = {}
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2))

    # model card
    (output_dir / "README.md").write_text(
        build_model_card(size, cfg, tokenizer_name, n_params)
    )

    print(f"saved → {output_dir}")

    if push:
        from huggingface_hub import HfApi
        api = HfApi()
        rid = repo_id(size)
        print(f"creating repo: {rid}")
        api.create_repo(repo_id=rid, repo_type="model", exist_ok=True, private=False)
        print(f"uploading...")
        api.upload_folder(folder_path=str(output_dir), repo_id=rid, repo_type="model")
        print(f"pushed → https://huggingface.co/{rid}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True,
                        choices=list(MODEL_CONFIGS) + ["all"],
                        help="Model size or 'all' to init every size")
    parser.add_argument("--tokenizer", default="google/byt5-small",
                        help="HuggingFace tokenizer name or local path")
    parser.add_argument("--output-dir", default=None,
                        help="Local output directory (default: model_zoo/{name})")
    parser.add_argument("--no-push", action="store_true",
                        help="Skip pushing to HuggingFace Hub")
    args = parser.parse_args()

    sizes = list(MODEL_CONFIGS) if args.size == "all" else [args.size]

    for size in sizes:
        out = Path(args.output_dir) if args.output_dir and len(sizes) == 1 \
              else Path("model_zoo") / model_name(size)
        init_and_save(size, args.tokenizer, out, push=not args.no_push)

    print("\ndone.")


if __name__ == "__main__":
    main()
