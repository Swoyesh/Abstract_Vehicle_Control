import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Tokenizer, T5ForConditionalGeneration, T5EncoderModel
import json
import re
from collections import defaultdict

# ---- Config ----
MODEL_NAME = "t5-small"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SRC_LEN = 128
MAX_TGT_LEN = 128
BATCH_SIZE = 8
LEARNING_RATE = 3e-4
NUM_EPOCHS = 30 

# Task loss weights
TASK_WEIGHTS = {
    'generation': 1.0,
    'intent_classification': 0.3,
    'slot_detection': 0.2,
    'num_intents': 0.15
}

# Intent and slot type mappings
INTENT_TYPES = ['MOVE', 'STOP', 'WAIT', 'TURN', 'CONTINUE']
SLOT_TYPES = ['action', 'direction', 'duration', 'distance', 'speed', 'destination']

# ---- Tokenizer ----
special_tokens_dict = {'additional_special_tokens': ['<plan>', '</plan>', '<intent>', '</intent>', '<none>']}
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.add_special_tokens(special_tokens_dict)

# ---- Multi-Task Model ----
class MultiTaskT5(nn.Module):
    """
    Multi-task T5 model that performs:
    1. Plan generation (seq2seq)
    2. Intent classification (how many intents: 1, 2, or 3+)
    3. Slot type detection (which slots are present)
    """
    def __init__(self, model_name, num_intent_classes=4, num_slot_types=6):
        super().__init__()
        # Main T5 model for generation
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name)
        self.t5.resize_token_embeddings(len(tokenizer))

        # Get hidden size
        self.hidden_size = self.t5.config.d_model

        # Task-specific heads
        # Head 1: Intent count classification (0, 1, 2, 3+)
        self.intent_count_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_intent_classes)
        )

        # Head 2: Slot type detection (multi-label binary classification)
        self.slot_detector = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_slot_types)
        )

        # Head 3: Intent type classification (multi-label for multiple intents)
        self.intent_type_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, len(INTENT_TYPES))
        )

    def forward(self, input_ids, attention_mask, labels=None,
                intent_count_labels=None, slot_labels=None, intent_type_labels=None):
        """
        Forward pass for all tasks
        """
        # Get encoder outputs for classification tasks
        encoder_outputs = self.t5.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # Pool encoder outputs (mean pooling over sequence)
        encoder_hidden = encoder_outputs.last_hidden_state
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(encoder_hidden.size()).float()
        sum_hidden = torch.sum(encoder_hidden * attention_mask_expanded, dim=1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_hidden / sum_mask  # [batch_size, hidden_size]

        # Task 1: Plan generation
        if labels is not None:
            gen_outputs = self.t5(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            gen_loss = gen_outputs.loss
        else:
            gen_loss = None

        # Task 2: Intent count classification
        intent_count_logits = self.intent_count_classifier(pooled_output)
        if intent_count_labels is not None:
            intent_count_loss = F.cross_entropy(intent_count_logits, intent_count_labels)
        else:
            intent_count_loss = None

        # Task 3: Slot type detection (multi-label)
        slot_logits = self.slot_detector(pooled_output)
        if slot_labels is not None:
            slot_loss = F.binary_cross_entropy_with_logits(slot_logits, slot_labels)
        else:
            slot_loss = None

        # Task 4: Intent type classification (multi-label)
        intent_type_logits = self.intent_type_classifier(pooled_output)
        if intent_type_labels is not None:
            intent_type_loss = F.binary_cross_entropy_with_logits(intent_type_logits, intent_type_labels)
        else:
            intent_type_loss = None

        # Combine losses
        total_loss = None
        if gen_loss is not None:
            total_loss = TASK_WEIGHTS['generation'] * gen_loss
            if intent_count_loss is not None:
                total_loss += TASK_WEIGHTS['num_intents'] * intent_count_loss
            if slot_loss is not None:
                total_loss += TASK_WEIGHTS['slot_detection'] * slot_loss
            if intent_type_loss is not None:
                total_loss += TASK_WEIGHTS['intent_classification'] * intent_type_loss

        return {
            'loss': total_loss,
            'gen_loss': gen_loss,
            'intent_count_loss': intent_count_loss,
            'slot_loss': slot_loss,
            'intent_type_loss': intent_type_loss,
            'intent_count_logits': intent_count_logits,
            'slot_logits': slot_logits,
            'intent_type_logits': intent_type_logits
        }

    def generate(self, input_ids, attention_mask, max_length=128, num_beams=4):
        """Generation for inference"""
        return self.t5.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )

# ---- Dataset with Multi-Task Labels ----
class MultiTaskDataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path, tokenizer, max_src_len=128, max_tgt_len=128):
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                src = obj["utterance"]
                tgt = obj["plan"]

                # Extract additional labels from the plan
                intent_count, slot_types, intent_types = self._extract_labels(tgt)

                self.examples.append({
                    'utterance': src,
                    'plan': tgt,
                    'intent_count': intent_count,
                    'slot_types': slot_types,
                    'intent_types': intent_types
                })

        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def _extract_labels(self, plan_str):
        """Extract multi-task labels from plan string"""
        # Count intents
        num_intents = plan_str.count('<intent>')
        intent_count = min(num_intents, 3)  # 0, 1, 2, 3+ (capped at 3)

        # Extract slot types present
        slot_types_present = set()
        for slot in SLOT_TYPES:
            if f'{slot}:' in plan_str:
                slot_types_present.add(slot)

        # Extract intent types
        intent_types_present = set()
        # Parse actions from the plan
        actions = re.findall(r'action:\s*(\w+)', plan_str)
        for action in actions:
            action_lower = action.lower()
            if action_lower in ['go', 'move', 'travel', 'head', 'proceed']:
                intent_types_present.add('MOVE')
            elif action_lower in ['stop', 'halt']:
                intent_types_present.add('STOP')
            elif action_lower in ['wait', 'pause']:
                intent_types_present.add('WAIT')
            elif action_lower in ['turn', 'rotate']:
                intent_types_present.add('TURN')
            elif action_lower in ['continue']:
                intent_types_present.add('CONTINUE')

        return intent_count, slot_types_present, intent_types_present

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        # Encode source
        src_enc = self.tokenizer(
            example['utterance'],
            truncation=True,
            padding="max_length",
            max_length=self.max_src_len,
            return_tensors="pt"
        )

        # Encode target
        tgt_enc = self.tokenizer(
            example['plan'],
            truncation=True,
            padding="max_length",
            max_length=self.max_tgt_len,
            return_tensors="pt"
        )

        # Prepare labels for generation (replace pad tokens with -100)
        labels = tgt_enc["input_ids"].squeeze(0).clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        # Prepare intent count label (0, 1, 2, 3+)
        intent_count_label = example['intent_count']

        # Prepare slot type labels (multi-hot encoding)
        slot_labels = torch.zeros(len(SLOT_TYPES))
        for i, slot in enumerate(SLOT_TYPES):
            if slot in example['slot_types']:
                slot_labels[i] = 1.0

        # Prepare intent type labels (multi-hot encoding)
        intent_type_labels = torch.zeros(len(INTENT_TYPES))
        for i, intent in enumerate(INTENT_TYPES):
            if intent in example['intent_types']:
                intent_type_labels[i] = 1.0

        return {
            "input_ids": src_enc["input_ids"].squeeze(0),
            "attention_mask": src_enc["attention_mask"].squeeze(0),
            "labels": labels,
            "intent_count_labels": intent_count_label,
            "slot_labels": slot_labels,
            "intent_type_labels": intent_type_labels
        }

# ---- Evaluation Metrics ----
def compute_slot_accuracy(preds, labels):
    """Compute slot accuracy: percentage of slots that match"""
    def extract_slots(plan):
        # Modify regex to handle special tokens if present
        slots = re.findall(r'(\w+):\s*([^;<>]+)', plan)
        return set((k.strip(), v.strip()) for k, v in slots)

    total = 0
    correct = 0
    for pred, label in zip(preds, labels):
        pred_slots = extract_slots(pred)
        label_slots = extract_slots(label)
        total += len(label_slots)
        correct += len(pred_slots & label_slots)
    return correct / total if total > 0 else 0.0

def compute_intent_accuracy(logits, labels):
    """Compute intent count classification accuracy"""
    preds = torch.argmax(logits, dim=-1)
    correct = (preds == labels).sum().item()
    return correct / len(labels)

def compute_multilabel_f1(logits, labels, threshold=0.5):
    """Compute F1 for multi-label classification"""
    preds = (torch.sigmoid(logits) > threshold).float()

    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall

# ---- Training Loop ----
def train_multitask(train_jsonl, val_jsonl=None):
    """Multi-task training loop"""
    train_ds = MultiTaskDataset(train_jsonl, tokenizer, MAX_SRC_LEN, MAX_TGT_LEN)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    val_loader = None
    if val_jsonl:
        val_ds = MultiTaskDataset(val_jsonl, tokenizer, MAX_SRC_LEN, MAX_TGT_LEN)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize multi-task model
    model = MultiTaskT5(MODEL_NAME, num_intent_classes=4, num_slot_types=len(SLOT_TYPES)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Learning rate scheduler and early stopping
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(optimizer, 'max', patience=2, factor=0.5)

    patience = 3
    best_slot_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(NUM_EPOCHS):
        # Training phase
        model.train()
        train_metrics = defaultdict(float)

        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            intent_count_labels = batch["intent_count_labels"].to(DEVICE)
            slot_labels = batch["slot_labels"].to(DEVICE)
            intent_type_labels = batch["intent_type_labels"].to(DEVICE)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                intent_count_labels=intent_count_labels,
                slot_labels=slot_labels,
                intent_type_labels=intent_type_labels
            )

            loss = outputs['loss']

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Accumulate metrics
            train_metrics['total_loss'] += loss.item()
            if outputs['gen_loss'] is not None:
                train_metrics['gen_loss'] += outputs['gen_loss'].item()
            if outputs['intent_count_loss'] is not None:
                train_metrics['intent_count_loss'] += outputs['intent_count_loss'].item()
            if outputs['slot_loss'] is not None:
                train_metrics['slot_loss'] += outputs['slot_loss'].item()
            if outputs['intent_type_loss'] is not None:
                train_metrics['intent_type_loss'] += outputs['intent_type_loss'].item()

        # Average training metrics
        num_batches = len(train_loader)
        for key in train_metrics:
            train_metrics[key] /= num_batches

        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*70}")
        print(f"Training Losses:")
        print(f"  Total Loss: {train_metrics['total_loss']:.4f}")
        print(f"  Generation Loss: {train_metrics['gen_loss']:.4f}")
        print(f"  Intent Count Loss: {train_metrics['intent_count_loss']:.4f}")
        print(f"  Slot Detection Loss: {train_metrics['slot_loss']:.4f}")
        print(f"  Intent Type Loss: {train_metrics['intent_type_loss']:.4f}")

        # Validation phase
        if val_loader:
            model.eval()
            val_metrics = defaultdict(float)

            val_preds = []
            val_labels_text = []
            all_intent_logits = []
            all_intent_labels = []
            all_slot_logits = []
            all_slot_labels = []
            all_intent_type_logits = []
            all_intent_type_labels = []

            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(DEVICE)
                    attention_mask = batch["attention_mask"].to(DEVICE)
                    labels = batch["labels"].to(DEVICE)
                    intent_count_labels = batch["intent_count_labels"].to(DEVICE)
                    slot_labels = batch["slot_labels"].to(DEVICE)
                    intent_type_labels = batch["intent_type_labels"].to(DEVICE)

                    # Forward pass
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        intent_count_labels=intent_count_labels,
                        slot_labels=slot_labels,
                        intent_type_labels=intent_type_labels
                    )

                    # Accumulate losses
                    val_metrics['total_loss'] += outputs['loss'].item()
                    if outputs['gen_loss'] is not None:
                        val_metrics['gen_loss'] += outputs['gen_loss'].item()

                    # Generate predictions
                    gen_outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_length=MAX_TGT_LEN,
                        num_beams=2
                    )

                    # Decode predictions, keeping special tokens
                    preds = [tokenizer.decode(g, skip_special_tokens=False) for g in gen_outputs]
                    val_preds.extend(preds)

                    # Decode labels, keeping special tokens
                    for l in labels:
                        l = l.tolist()
                        l = [x if x != -100 else tokenizer.pad_token_id for x in l]
                        val_labels_text.append(tokenizer.decode(l, skip_special_tokens=False))

                    # Collect classification outputs
                    all_intent_logits.append(outputs['intent_count_logits'])
                    all_intent_labels.append(intent_count_labels)
                    all_slot_logits.append(outputs['slot_logits'])
                    all_slot_labels.append(slot_labels)
                    all_intent_type_logits.append(outputs['intent_type_logits'])
                    all_intent_type_labels.append(intent_type_labels)

            # Compute metrics
            num_val_batches = len(val_loader)
            for key in val_metrics:
                val_metrics[key] /= num_val_batches

            # Slot accuracy - Note: compute_slot_accuracy might need adjustment if special tokens affect regex
            slot_acc = compute_slot_accuracy(val_preds, val_labels_text)

            # Intent count accuracy
            intent_logits = torch.cat(all_intent_logits, dim=0)
            intent_labels = torch.cat(all_intent_labels, dim=0)
            intent_acc = compute_intent_accuracy(intent_logits, intent_labels)

            # Slot detection F1
            slot_logits = torch.cat(all_slot_logits, dim=0)
            slot_labels = torch.cat(all_slot_labels, dim=0)
            slot_f1, slot_prec, slot_rec = compute_multilabel_f1(slot_logits, slot_labels)

            # Intent type F1
            intent_type_logits = torch.cat(all_intent_type_logits, dim=0)
            intent_type_labels = torch.cat(all_intent_type_labels, dim=0)
            intent_type_f1, _, _ = compute_multilabel_f1(intent_type_logits, intent_type_labels)


            print(f"\nValidation Results:")
            print(f"  Total Loss: {val_metrics['total_loss']:.4f}")
            print(f"  Generation Loss: {val_metrics['gen_loss']:.4f}")
            print(f"  Slot Accuracy: {slot_acc:.4f}")
            print(f"  Intent Count Accuracy: {intent_acc:.4f}")
            print(f"  Slot Detection F1: {slot_f1:.4f} (P={slot_prec:.4f}, R={slot_rec:.4f})")
            print(f"  Intent Type F1: {intent_type_f1:.4f}")

            # Learning rate scheduling
            scheduler.step(slot_acc)

            # Early stopping based on slot accuracy
            if slot_acc > best_slot_acc:
                best_slot_acc = slot_acc
                epochs_no_improve = 0
                torch.save(model.state_dict(), "best_multitask_model.pt")
                tokenizer.save_pretrained("multitask_tokenizer")
                print(f"  ✓ New best model saved! (Slot Acc: {best_slot_acc:.4f})")
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break

    print(f"\n{'='*70}")
    print(f"Training Complete!")
    print(f"Best Slot Accuracy: {best_slot_acc:.4f}")
    print(f"{'='*70}\n")

    # Save final model and tokenizer
    torch.save(model.state_dict(), "final_multitask_model.pt")
    tokenizer.save_pretrained("multitask_tokenizer")


# ---- Inference Functions ----
def load_model(model_path, tokenizer_path=None):
    """Load trained multi-task model"""
    model = MultiTaskT5(MODEL_NAME, num_intent_classes=4, num_slot_types=len(SLOT_TYPES)).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    if tokenizer_path:
        global tokenizer
        tokenizer = T5Tokenizer.from_pretrained(tokenizer_path)

    return model

def predict_multitask(model, utterances, max_len=MAX_TGT_LEN):
    """Generate predictions with all auxiliary task outputs"""
    model.eval()

    inputs = tokenizer(
        utterances,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SRC_LEN
    ).to(DEVICE)

    with torch.no_grad():
        # Get encoder outputs for classification
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        # Generate plans
        gen_outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_len,
            num_beams=4
        )

        # Decode generated output, keeping special tokens
        # Decode generated output, keeping special tokens but removing T5-specific ones
        plans = [tokenizer.decode(g, skip_special_tokens=False) for g in gen_outputs]

        # Clean up T5-specific tokens and ensure <plan> and </plan> wrapping
        cleaned_plans = []
        for plan in plans:
            # Remove leading <pad> and <none> and trailing </s>
            cleaned_plan = re.sub(r'^<pad>\s*<none>\s*', '', plan)
            cleaned_plan = re.sub(r'\s*</s>+$', '', cleaned_plan)
            # Ensure it starts with <plan> and ends with </plan>
            if not cleaned_plan.strip().startswith('<plan>'):
                 cleaned_plan = '<plan>' + (cleaned_plan.strip() if cleaned_plan.strip() else '')
            if not cleaned_plan.strip().endswith('</plan>'):
                cleaned_plan = (cleaned_plan.strip() if cleaned_plan.strip() else '') + '</plan>'
            cleaned_plans.append(cleaned_plan)


        # Get auxiliary predictions (these are not directly affected by decoding special tokens)
        intent_counts = torch.argmax(outputs['intent_count_logits'], dim=-1).cpu().numpy()
        slot_preds = (torch.sigmoid(outputs['slot_logits']) > 0.5).cpu().numpy()
        intent_type_preds = (torch.sigmoid(outputs['intent_type_logits']) > 0.5).cpu().numpy()

    results = []
    for i, plan in enumerate(cleaned_plans): # Use cleaned_plans here
        result = {
            'utterance': utterances[i],
            'plan': plan,
            'predicted_intent_count': int(intent_counts[i]),
            'predicted_slots': [SLOT_TYPES[j] for j in range(len(SLOT_TYPES)) if slot_preds[i][j]],
            'predicted_intent_types': [INTENT_TYPES[j] for j in range(len(INTENT_TYPES)) if intent_type_preds[i][j]]
        }
        results.append(result)

    return results

def parse_linearized_plan(plan_str):
    """Convert linearized plan to JSON structure"""
    plan = {"plan": []}
    # Updated regex to handle potential variations in spacing and the <none> token
    intent_blocks = re.findall(r'<intent>(.*?)</intent>', plan_str)

    for block in intent_blocks:
        intent = {}
        # Updated regex to correctly capture slot values, including '<none>'
        slot_matches = re.findall(r'(\w+):\s*([^;]+)', block)
        for key, value in slot_matches:
             intent[key.strip()] = value.strip()
        plan["plan"].append(intent)

    return plan

def parse_linearized_plan_to_string(plan_dict):
    """
    Convert a plan dictionary to a linearized plan string in the required format.
    """
    plan_str = "<plan>"
    for intent in plan_dict["plan"]:
        plan_str += " <intent>"
        for slot in ["action", "direction", "duration", "distance", "speed", "destination"]:
            # Use get with '<none>' as default for missing slots
            plan_str += f" {slot}:{intent.get(slot, '<none>')} ;"
        plan_str = plan_str.rstrip(';')  # Remove last semicolon
        plan_str += " </intent>"
    plan_str += " </plan>"
    return plan_str


# ---- Main Execution ----
if __name__ == "__main__":
    print("\n" + "="*70)
    print("Multi-Task T5 Training for Navigation Planning")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Max Epochs: {NUM_EPOCHS}")
    print(f"\nTask Weights:")
    for task, weight in TASK_WEIGHTS.items():
        print(f"  {task}: {weight}")
    print("="*70 + "\n")

    # Train model
    model = train_multitask("train.jsonl", "val.jsonl")

    # Test inference
    print("\n" + "="*70)
    print("Testing Multi-Task Inference")
    print("="*70 + "\n")

    test_utterances = [
        "go east for 10m at medium speed and stop there",
        "go east about 2min at medium speed then continue to the barracks",
        "move fast toward the hangar",
        "go to the assembly line then move 40 feet south at low speed then stop",
    ]

    # Load the best model for testing
    try:
        # Load the best saved model
        model = load_model("best_multitask_model.pt", "multitask_tokenizer")
        print("Loaded best model for testing.")
    except FileNotFoundError:
        print("Best model not found, using the final trained model.")
        # Use the model trained in the current run if best model not found
        pass # The 'model' variable already holds the final trained model

    results = predict_multitask(model, test_utterances)

    for result in results:
        print(f"Input: {result['utterance']}")
        print(f"Plan: {result['plan']}") # Keep the linearized plan output
        print(f"Intent Count: {result['predicted_intent_count']}")
        print(f"Detected Slots: {', '.join(result['predicted_slots']) if result['predicted_slots'] else 'None'}")
        print(f"Intent Types: {', '.join(result['predicted_intent_types']) if result['predicted_intent_types'] else 'None'}")
        # Removed Parsed JSON section as requested
        print("-" * 70)