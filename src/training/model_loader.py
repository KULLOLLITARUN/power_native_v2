from __future__ import annotations

from unsloth import FastLanguageModel
import torch


def load_model(config: dict):
    if not torch.cuda.is_available():
        raise RuntimeError("❌ GPU not detected. Training requires CUDA.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["model_name"],
        max_seq_length=int(config["max_seq_length"]),
        dtype=torch.bfloat16,
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        trust_remote_code=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(config.get("lora_r", 32)),
        target_modules=config.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        lora_alpha=int(config.get("lora_alpha", 64)),
        # Fix 7: Set lora_dropout to 0.0 to enable Unsloth's fastest kernel patching.
        # With dropout=0.05, Unsloth patches 0 QKV/O/MLP layers (performance hit).
        # With dropout=0.0, Unsloth can apply full fast kernel optimizations.
        # The model has enough data (25K samples) that dropout regularization is not needed.
        lora_dropout=float(config.get("lora_dropout", 0.0)),
        bias="none",
        use_gradient_checkpointing=config.get("use_gradient_checkpointing", "unsloth"),
    )

    print("⚙️ QLoRA adapters applied")
    return model, tokenizer