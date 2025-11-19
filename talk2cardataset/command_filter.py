import json
import torch
from sentence_transformers import SentenceTransformer, util

# File paths
train_path = "train.jsonl"
commands_path = "extracted_commands.txt"
output_path = "filtered_commands.txt"

# 1️⃣ Load reference utterances
reference_utterances = []
with open(train_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            item = json.loads(line)
            if "utterance" in item:
                reference_utterances.append(item["utterance"])
        except json.JSONDecodeError:
            continue

print(f"Loaded {len(reference_utterances)} reference utterances.")

# 2️⃣ Load extracted commands
with open(commands_path, "r", encoding="utf-8") as f:
    extracted_commands = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(extracted_commands)} extracted commands.")

# 3️⃣ Initialize model with CUDA if available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

# 4️⃣ Encode all sentences
ref_emb = model.encode(reference_utterances, convert_to_tensor=True, device=device, show_progress_bar=True)
ext_emb = model.encode(extracted_commands, convert_to_tensor=True, device=device, show_progress_bar=True)

# 5️⃣ Compute cosine similarity & filter
threshold = 0.70
filtered_commands = []

for i, cmd in enumerate(extracted_commands):
    sims = util.cos_sim(ext_emb[i], ref_emb)
    if float(sims.max()) >= threshold:
        filtered_commands.append(cmd)

# 6️⃣ Save results
with open(output_path, "w", encoding="utf-8") as f:
    for cmd in filtered_commands:
        f.write(cmd + "\n")

print(f"✅ {len(filtered_commands)} similar commands saved to {output_path}")
