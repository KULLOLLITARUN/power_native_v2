from __future__ import annotations

import os
from datasets import load_dataset
from transformers import AutoTokenizer


def _load_json_dataset(path: str):
    return load_dataset("json", data_files=path, split="train")


def load_and_tokenize(
    train_dataset_path: str,
    val_dataset_path: str,
    model_name: str,
    max_seq_length: int,
    num_proc: int = 4,
):
    print("🔎 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("📦 Loading train dataset...")
    train_dataset = _load_json_dataset(train_dataset_path)
    print(f"📊 Train size: {len(train_dataset)} samples")

    val_dataset = None
    if val_dataset_path and os.path.exists(val_dataset_path) and os.path.getsize(val_dataset_path) > 0:
        print("📦 Loading validation dataset...")
        val_dataset = _load_json_dataset(val_dataset_path)
        print(f"📊 Validation size: {len(val_dataset)} samples")

    def format_chatml(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_dataset = train_dataset.map(
        format_chatml,
        remove_columns=train_dataset.column_names,
        num_proc=max(1, num_proc),
    )

    if val_dataset is not None:
        val_dataset = val_dataset.map(
            format_chatml,
            remove_columns=val_dataset.column_names,
            num_proc=max(1, num_proc),
        )

    train_dataset = train_dataset.shuffle(seed=42)
    if val_dataset is not None:
        val_dataset = val_dataset.shuffle(seed=42)

    print(f"✅ Datasets formatted successfully (max_seq_length={max_seq_length})")
    return train_dataset, val_dataset, tokenizer
