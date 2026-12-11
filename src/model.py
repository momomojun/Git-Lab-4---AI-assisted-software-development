"""Base model and LoRA preparation helpers."""


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # GPT-2 has no padding token; reuse end-of-sequence so batches can be padded.
    if getattr(tokenizer, "pad_token", "") is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        # GPT-2 combines query, key, and value in one Conv1D layer named c_attn.
        target_modules=["c_attn"],
        fan_in_fan_out=True,
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training.

    A real PyTorch model is wrapped with LoRA adapters so only the small
    adapter weights are trained. The returned model is marked as prepared.
    """
    if hasattr(model, "named_modules"):
        from peft import get_peft_model

        model = get_peft_model(model, create_lora_config())
    model.is_prepared = True
    return model
