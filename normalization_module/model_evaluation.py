# model_evaluation.py
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)
import evaluate

# -----------------------------
# CONFIG
# -----------------------------
DATASET_FILE = "normalized_dataset.csv"
MODEL_SAVE_PATH = "./fine_tuned_t5_normalization"
MODEL_NAME = "t5-small"
PREFIX = "normalize command "

# -----------------------------
# FUNCTIONS
# -----------------------------
def load_dataset():
    print("Loading dataset...")
    df = pd.read_csv(DATASET_FILE)
    df = df.rename(columns={"Input Tokens": "source_text", "Normalized Tokens": "target_text"})
    df["source_text"] = PREFIX + df["source_text"]
    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1)
    print("Dataset loaded. Train:", len(dataset["train"]), 
          "Test:", len(dataset["test"]))
    return dataset

def load_model_and_tokenizer():
    print("Loading trained model checkpoint...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_SAVE_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_SAVE_PATH)
    print("Model loaded successfully.")
    return model, tokenizer

def preprocess_function(examples, tokenizer):
    model_inputs = tokenizer(
        examples["source_text"],
        max_length=128,
        truncation=True,
        padding="max_length"
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples["target_text"],
            max_length=128,
            truncation=True,
            padding="max_length"
        )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def compute_metrics(eval_preds, tokenizer):
    preds, labels = eval_preds
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Exact Match Accuracy
    exact_matches = [
        int(pred.strip() == label.strip())
        for pred, label in zip(decoded_preds, decoded_labels)
    ]
    exact_match_accuracy = sum(exact_matches) / len(exact_matches)

    # BLEU expects tokenized lists
    bleu_metric = evaluate.load("bleu")
    bleu = bleu_metric.compute(
        predictions=[p.split() for p in decoded_preds],
        references=[[l.split()] for l in decoded_labels]
    )

    # ROUGE
    rouge_metric = evaluate.load("rouge")
    rouge = rouge_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels
    )

    return {
        "exact_match_accuracy": exact_match_accuracy,
        "bleu": bleu["bleu"],
        "rouge1": rouge["rouge1"],
        "rougeL": rouge["rougeL"]
    }

def main():
    dataset = load_dataset()
    model, tokenizer = load_model_and_tokenizer()

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir="./eval_tmp",
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        do_train=False,
        do_eval=True,
        logging_strategy="no",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        eval_dataset=tokenized_datasets["test"],
        compute_metrics=lambda preds_labels: compute_metrics(preds_labels, tokenizer),
    )

    print("\nRunning evaluation...")
    results = trainer.evaluate()

    print("\n===== FINAL EVALUATION METRICS =====")
    print(f"Exact Match Accuracy: {results['eval_exact_match_accuracy']:.4f}")
    print(f"BLEU: {results['eval_bleu']:.4f}")
    print(f"ROUGE-1: {results['eval_rouge1']:.4f}")
    print(f"ROUGE-L: {results['eval_rougeL']:.4f}")
    print("====================================")

# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    main()
