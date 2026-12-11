"""Dataset loading, preparation, and tokenization helpers."""

import json

from .config import MAX_LENGTH


def format_prompt(text):
    """Build the prompt the model sees before it writes a label."""
    return f"Issue: {text}\nCategory:"


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of examples")
    return [prepare_example(example) for example in data]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("each example must be a JSON object")

    text = example.get("text")
    label = example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("example 'text' must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("example 'label' must be a non-empty string")

    return {"text": text.strip(), "label": label.strip().lower()}


def tokenize_dataset(dataset, tokenizer):
    """Tokenize prepared examples with a Hugging Face tokenizer.

    Each example becomes "Issue: ... Category: <label>" so the causal model
    learns to write the label after the prompt. Labels copy the input ids,
    with padding set to -100 so the loss ignores it.
    """
    eos = getattr(tokenizer, "eos_token", None) or ""
    tokenized = []
    for example in dataset:
        example = prepare_example(example)
        full_text = f"{format_prompt(example['text'])} {example['label']}{eos}"
        encoded = tokenizer(
            full_text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded["attention_mask"])
        labels = [
            token if mask == 1 else -100
            for token, mask in zip(input_ids, attention_mask)
        ]
        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    return tokenized
