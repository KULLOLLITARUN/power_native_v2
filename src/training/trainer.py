from __future__ import annotations

import logging
import warnings

logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

from transformers import TrainingArguments
from trl import SFTTrainer

try:
    from trl import SFTConfig  # newer TRL
except Exception:
    SFTConfig = None


def _unsloth_is_active() -> bool:
    """
    Return True when Unsloth has patched SFTTrainer.

    Unsloth replaces SFTTrainer.__init__ with _unsloth___init__().
    That patched init reads the tokenizer from the model object and
    therefore rejects *any* tokenizer-related kwarg.  It also rejects
    SFTConfig because SFTConfig stores a tokenizer reference internally
    which the patched init tries to forward — and errors.

    When Unsloth is active we must use plain TrainingArguments (NOT
    SFTConfig) and pass packing/dataset_text_field/max_seq_length
    directly to SFTTrainer without any tokenizer kwarg.
    """
    init_name = getattr(SFTTrainer.__init__, "__name__", "")
    return "unsloth" in init_name.lower()


def _validate_dataset_columns(dataset, name: str) -> None:
    if dataset is None:
        return
    columns = list(getattr(dataset, "column_names", []) or [])
    if "text" not in columns:
        raise ValueError(
            f"{name} dataset must contain a 'text' column. Found columns: {columns}"
        )


def _common_training_kwargs(config: dict, has_eval: bool) -> dict:
    return dict(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config.get("eval_batch_size", 8),
        gradient_accumulation_steps=config["gradient_accumulation"],
        num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        logging_steps=config.get("logging_steps", 25),
        save_steps=config.get("save_steps", 500),
        eval_steps=config.get("eval_steps", 500),
        save_total_limit=config.get("save_total_limit", 2),
        bf16=True,
        report_to=["mlflow"],
        remove_unused_columns=False,
        weight_decay=config.get("weight_decay", 0.01),
        warmup_steps=int(config.get("warmup_steps", 100)),
        max_grad_norm=config.get("max_grad_norm", 0.3),
        eval_strategy="steps" if has_eval else "no",
        save_strategy="steps",
        load_best_model_at_end=has_eval,
        include_num_input_tokens_seen=False,
    )


def _build_trainer(model, tokenizer, train_dataset, val_dataset, config, callbacks, has_eval):
    dataset_text_field = config.get("dataset_text_field", "text")
    packing            = config.get("packing", True)
    max_len            = int(config["max_seq_length"])
    common             = _common_training_kwargs(config, has_eval)

    base = dict(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if has_eval else None,
        callbacks=callbacks or [],
    )

    # ── PATH A: Unsloth has patched SFTTrainer ────────────────────────────────
    # Use plain TrainingArguments — NOT SFTConfig. SFTConfig stores a tokenizer
    # reference internally; _unsloth___init__ tries to forward it as a kwarg and
    # errors. Pass packing/dataset_text_field/max_seq_length directly to
    # SFTTrainer. Do NOT pass any tokenizer kwarg — Unsloth reads it from the model.
    if _unsloth_is_active():
        print("  info: Unsloth-patched SFTTrainer detected — using TrainingArguments path.")
        args = TrainingArguments(**common)
        return SFTTrainer(
            **base,
            args=args,
            dataset_text_field=dataset_text_field,
            max_seq_length=max_len,
            packing=packing,
        )

    # ── PATH B: Standard TRL with SFTConfig ───────────────────────────────────
    if SFTConfig is not None:
        args = SFTConfig(
            **common,
            dataset_text_field=dataset_text_field,
            packing=packing,
            max_length=max_len,
        )
        errors_b = []
        for tok_kwargs in [{"processing_class": tokenizer}, {"tokenizer": tokenizer}, {}]:
            try:
                return SFTTrainer(**base, args=args, **tok_kwargs)
            except TypeError as e:
                if "unexpected keyword argument" in str(e):
                    errors_b.append(f"{list(tok_kwargs.keys()) or ['(none)']} -> {e}")
                    continue
                raise
        print(f"  warning: SFTConfig path failed ({errors_b}), trying legacy path.")

    # ── PATH C: Legacy TRL (no SFTConfig) ────────────────────────────────────
    args = TrainingArguments(**common)
    attempts = [
        {"processing_class": tokenizer, "dataset_text_field": dataset_text_field, "max_seq_length": max_len, "packing": packing},
        {"tokenizer":         tokenizer, "dataset_text_field": dataset_text_field, "max_seq_length": max_len, "packing": packing},
        {                                "dataset_text_field": dataset_text_field, "max_seq_length": max_len, "packing": packing},
        {"processing_class": tokenizer, "dataset_text_field": dataset_text_field, "max_length":     max_len, "packing": packing},
        {"tokenizer":         tokenizer, "dataset_text_field": dataset_text_field, "max_length":     max_len, "packing": packing},
        {                                "dataset_text_field": dataset_text_field, "max_length":     max_len, "packing": packing},
    ]
    errors_c = []
    for extra in attempts:
        try:
            return SFTTrainer(**base, args=args, **extra)
        except TypeError as e:
            if "unexpected keyword argument" in str(e):
                errors_c.append(f"{list(extra.keys())} -> {e}")
                continue
            raise

    raise RuntimeError(
        "Unable to construct SFTTrainer with the installed TRL/Unsloth versions.\n"
        + "\n".join(errors_c)
    )


def train(model, tokenizer, train_dataset, val_dataset, config, callbacks=None):
    has_eval = val_dataset is not None and len(val_dataset) > 0

    _validate_dataset_columns(train_dataset, "train")
    if has_eval:
        _validate_dataset_columns(val_dataset, "validation")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    if hasattr(model, "config"):
        model.config.use_cache = False

    trainer = _build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        callbacks=callbacks,
        has_eval=has_eval,
    )

    trainer.train()
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    return trainer
