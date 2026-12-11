"""Evaluation helpers for base and fine-tuned models."""

from . import config
from .data import format_prompt, load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    tokenizer = load_tokenizer(model_name)
    base_model = load_base_model(model_name)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    inputs = tokenizer(format_prompt(text), return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    # Decode only the newly generated tokens, not the prompt.
    prompt_length = len(inputs["input_ids"][0])
    generated = tokenizer.decode(
        output_ids[0][prompt_length:], skip_special_tokens=True
    )
    words = generated.strip().split()
    return words[0].strip(".,:;!?").lower() if words else ""


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    predictions = []
    correct = 0
    for example in test_data:
        try:
            predicted = predict(model, tokenizer, example["text"])
        except Exception:
            # A failed generation counts as a wrong answer instead of
            # stopping the whole evaluation.
            predicted = ""
        is_correct = predicted == example["label"].lower()
        correct += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "label": example["label"],
                "predicted": predicted,
                "correct": is_correct,
            }
        )

    total = len(test_data)
    return {
        "total_examples": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total else 0.0,
        "predictions": predictions,
    }


def print_report(name, result):
    """Print accuracy and each prediction for one model."""
    print(f"{name}")
    print(
        f"Accuracy: {result['accuracy']:.0%} "
        f"({result['correct_predictions']}/{result['total_examples']})"
    )
    for item in result["predictions"]:
        mark = "OK " if item["correct"] else "BAD"
        print(
            f"  [{mark}] expected={item['label']!r} "
            f"predicted={item['predicted']!r} | {item['text']}"
        )
    print()


if __name__ == "__main__":
    test_data = load_dataset(config.TEST_PATH)

    base_tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model = load_base_model(config.MODEL_NAME)
    print_report(
        "Base Model", evaluate_model(base_model, base_tokenizer, test_data)
    )

    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    print_report("Fine-Tuned Model", evaluate_model(model, tokenizer, test_data))
