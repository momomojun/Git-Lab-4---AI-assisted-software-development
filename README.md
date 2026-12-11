# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

After training and evaluation, record your results here:

```text
Base Model
Accuracy: 0% (0/6)

Fine-Tuned Model
Accuracy: 0% (0/6)
```

Run details: `sshleifer/tiny-gpt2`, LoRA on `c_attn` (r=8, alpha=16,
dropout=0.05), 1 epoch over the 6 training examples, learning rate 2e-4,
batch size 2. Only 128 of 102,842 parameters (0.12%) were trainable. The
training loss stayed at about 10.8 in every step, which is roughly
ln(50257): the model is still guessing uniformly over the vocabulary.

1. **Did fine-tuning improve the results?** No. Both models scored 0/6 and
   produced the same predictions ("stairs" and "factors"), so the adapter
   did not measurably change the model's behavior.
2. **Which examples were difficult?** All six. No test example was
   classified correctly; the model never produced any of the six label
   words.
3. **What effect did the training data have?** Very little. Six examples,
   one per label, seen once each (3 optimizer steps) are not enough signal
   to move even a small adapter. The pipeline worked end to end, but the
   data volume was too small to teach the label format.
4. **What would you change in the dataset?** Add many more examples per
   label (dozens at least), vary the wording, keep the labels balanced,
   and hold out a validation split to check for overfitting. Training for
   more epochs would also help the model learn the "Category: <label>"
   format.
5. **What are the limitations of this experiment?** `tiny-gpt2` is a test
   model with random-quality weights and a hidden size of 2, so it cannot
   represent the task. The test set has only 6 examples, so a single
   correct answer moves accuracy by about 17%. Exact-match scoring on the
   first generated word is strict, and greedy decoding was the only
   decoding method tried. The results show that the ModelOps workflow
   runs, not that LoRA works or fails on this task.

The goal is to understand the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
