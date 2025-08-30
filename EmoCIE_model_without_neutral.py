import os
import re
import emoji
import contractions
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import RobertaTokenizerFast, RobertaConfig, RobertaModel, get_linear_schedule_with_warmup
from sklearn.metrics import precision_recall_fscore_support
import pickle # We will use pickle to save our complex data

# ==============================================================================
# ========== SETUP AND CONFIGURATION ==========
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {device}")

# --- Configuration (Updated for "no neutral" run) ---
MODEL_SAVE_PATH = "best_roberta_classifier_no_neutral.pt" # New model path
OUTPUT_DATA_PATH = "roberta_test_set_outputs_no_neutral.pkl" # New output path
MAX_LENGTH = 256
BATCH_SIZE = 32
MODEL_NAME = "roberta-base"
NUM_EPOCHS = 20 # Can be reduced if training time is a concern
LEARNING_RATE_BACKBONE = 1e-5
LEARNING_RATE_CLASSIFIER = 5e-5

# ==============================================================================
# ========== DATA LOADING ==========
# ==============================================================================
print("[Info] Loading data...")
try:
    # --- Make sure these paths are correct for your supercomputer environment ---
    train_GE = pd.read_csv(".../data/train_clean.csv")
    val_GE   = pd.read_csv(".../data/val_clean.csv")
    test_GE  = pd.read_csv(".../data/test_clean.csv")

    with open(".../data/emotions.txt", "r") as f:
        GE_taxonomy = [line.strip() for line in f.read().split("\n") if line.strip()]
except FileNotFoundError as e:
    print(f"[Error] Data file not found: {e}. Please ensure the paths are correct.")
    exit()

# ==============================================================================
# ========== DATA PREPROCESSING (REMOVING NEUTRAL) ==========
# ==============================================================================
print("[Info] Filtering out 'neutral' emotion as per the notebook logic...")

# 1. Remove 'neutral' from the taxonomy list
if 'neutral' in GE_taxonomy:
    GE_taxonomy.remove('neutral')
    print(f"  - 'neutral' removed from taxonomy. New number of labels: {len(GE_taxonomy)}")

# Store original shapes for comparison
orig_train_shape, orig_val_shape, orig_test_shape = train_GE.shape, val_GE.shape, test_GE.shape

# 2. Drop the 'neutral' column from dataframes
train_GE = train_GE.drop(columns=['neutral'], errors='ignore')
val_GE = val_GE.drop(columns=['neutral'], errors='ignore')
test_GE = test_GE.drop(columns=['neutral'], errors='ignore')

# 3. Filter out rows that are now without any labels
# (i.e., samples that were ONLY labeled as 'neutral')
train_GE = train_GE.loc[train_GE[GE_taxonomy].sum(axis=1) > 0].reset_index(drop=True)
val_GE = val_GE.loc[val_GE[GE_taxonomy].sum(axis=1) > 0].reset_index(drop=True)
test_GE = test_GE.loc[test_GE[GE_taxonomy].sum(axis=1) > 0].reset_index(drop=True)

print(f"  - Train set reduced from {orig_train_shape} to {train_GE.shape}")
print(f"  - Val set reduced from   {orig_val_shape} to {val_GE.shape}")
print(f"  - Test set reduced from  {orig_test_shape} to {test_GE.shape}")

# ==============================================================================
# ========== TOKENIZER AND DATASET/DATALOADER SETUP ==========
# ==============================================================================
print(f"[Info] Initializing RoBERTa Tokenizer (Max Length: {MAX_LENGTH})...")
config = RobertaConfig.from_pretrained(MODEL_NAME, output_hidden_states=False, output_attentions=True)
tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME, config=config)

class EmotionDataset(Dataset):
    def __init__(self, texts: pd.Series, labels: np.ndarray, tokenizer: RobertaTokenizerFast, max_len: int):
        self.texts = texts.tolist()
        self.labels = labels.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text, add_special_tokens=True, max_length=self.max_len,
            truncation=True, padding="max_length", return_attention_mask=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32)
        }

# --- Create Datasets and DataLoaders ---
print("[Info] Creating Datasets and DataLoaders...")
X_train, y_train = train_GE["Clean_text"], train_GE.loc[:, GE_taxonomy].values
X_val, y_val = val_GE["Clean_text"], val_GE.loc[:, GE_taxonomy].values
X_test, y_test = test_GE["Clean_text"], test_GE.loc[:, GE_taxonomy].values

train_dataset = EmotionDataset(X_train, y_train, tokenizer, MAX_LENGTH)
val_dataset = EmotionDataset(X_val, y_val, tokenizer, MAX_LENGTH)
test_dataset = EmotionDataset(X_test, y_test, tokenizer, MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4) # No shuffle for test

# ==============================================================================
# ========== MODEL, LOSS, AND OPTIMIZER DEFINITION ==========
# ==============================================================================
class RobertaForMultiLabel(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout_prob: float):
        super(RobertaForMultiLabel, self).__init__()
        self.roberta = RobertaModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        nn.init.trunc_normal_(self.classifier.weight, std=config.initializer_range)
        if self.classifier.bias is not None: nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, return_att=False):
        outputs = self.roberta(
            input_ids=input_ids, attention_mask=attention_mask, output_attentions=return_att
        )
        dropped = self.dropout(outputs.pooler_output)
        logits = self.classifier(dropped)
        return (logits, outputs.attentions) if return_att else logits

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__(); self.alpha, self.gamma, self.reduction = alpha, gamma, reduction
    def forward(self, logits, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none"); pt = torch.exp(-bce_loss); loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        return loss.mean() if self.reduction == 'mean' else loss.sum()

class EarlyStopping:
    def __init__(self, patience=5, delta=1e-4):
        self.patience, self.counter, self.best_score, self.early_stop, self.delta, self.best_model_state = patience, 0, None, False, delta, None
    def __call__(self, score, model):
        if self.best_score is None or score > self.best_score + self.delta: self.best_score, self.counter, self.best_model_state = score, 0, {k: v.cpu() for k, v in model.state_dict().items()}
        else: self.counter += 1; self.early_stop = self.counter >= self.patience
    def load_best_weights(self, model):
        if self.best_model_state: model.load_state_dict(self.best_model_state)

def evaluate_macro_f1(model, loader):
    model.eval(); all_labels, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_labels.append(batch["labels"].cpu().numpy()); all_probs.append(torch.sigmoid(logits).cpu().numpy())
    y_true, y_pred = np.vstack(all_labels), (np.vstack(all_probs) > 0.5).astype(int)
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return macro_f1

# --- Initialize Model ---
print("[Info] Initializing RoBERTa model for Multi-Label Classification...")
# The number of labels is now correctly derived from the modified GE_taxonomy list
model = RobertaForMultiLabel(MODEL_NAME, num_labels=len(GE_taxonomy), dropout_prob=0.3)
model.to(device)

# ==============================================================================
# ========== MODEL TRAINING / LOADING ==========
# ==============================================================================
if os.path.exists(MODEL_SAVE_PATH):
    print(f"\n[Info] Found pre-trained model at '{MODEL_SAVE_PATH}'. Loading weights...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print("[Info] Model loaded successfully. Skipping training.")
else:
    print(f"\n[Info] No pre-trained model found. Starting training on {device}...")
    optimizer = AdamW([
        {'params': model.roberta.parameters(), 'lr': LEARNING_RATE_BACKBONE},
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE_CLASSIFIER}
    ])
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    criterion = FocalLoss(alpha=1, gamma=2)
    early_stopper = EarlyStopping(patience=5)
    best_macro_f1 = 0
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    for epoch in range(NUM_EPOCHS):
        model.train(); total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            if scaler:
                with torch.cuda.amp.autocast():
                    logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                    loss = criterion(logits, batch["labels"].to(device))
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss = criterion(logits, batch["labels"].to(device))
                loss.backward(); optimizer.step()
            scheduler.step(); total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        macro_f1 = evaluate_macro_f1(model, val_loader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Macro-F1: {macro_f1:.4f}")

        early_stopper(macro_f1, model)
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> New best model saved to '{MODEL_SAVE_PATH}'")

        if early_stopper.early_stop: print("[Info] Early stopping triggered."); break

    print("\n[Info] Training finished.")
    early_stopper.load_best_weights(model)

# ==============================================================================
# ========== GENERATE AND SAVE PREDICTIONS ON TEST SET ==========
# ==============================================================================
print(f"\n[Info] Generating predictions for the test set...")
model.eval()

# These lists will store all the outputs
all_texts = X_test.tolist() # The original text
all_true_labels = []
all_pred_probs = []
all_attentions = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Request both logits and attention scores from the model
        logits, attentions = model(input_ids, attention_mask, return_att=True)

        # Convert predictions and labels to numpy arrays on the CPU
        probs = torch.sigmoid(logits).cpu().numpy()
        labels = batch["labels"].cpu().numpy()

        # Move attention tensors to CPU and detach from the graph
        # We only need the final layer's attention for most analyses
        final_layer_attention = attentions[-1].cpu()

        all_true_labels.append(labels)
        all_pred_probs.append(probs)
        all_attentions.append(final_layer_attention)

# Concatenate results from all batches
all_true_labels = np.vstack(all_true_labels)
all_pred_probs = np.vstack(all_pred_probs)
# all_attentions is a list of tensors, which is fine for pickle
# For more efficiency with very large data, you could concatenate them into one giant tensor
# all_attentions = torch.cat(all_attentions, dim=0)

# --- Create a dictionary to hold all the data ---
output_data = {
    'texts': all_texts,
    'true_labels': all_true_labels,
    'predicted_probabilities': all_pred_probs,
    'attention_scores': all_attentions, # This will be a list of tensors
    'ge_taxonomy': GE_taxonomy # Also save the label taxonomy for convenience
}

# --- Save the data to a file using pickle ---
print(f"[Info] Saving test set outputs to '{OUTPUT_DATA_PATH}'...")
with open(OUTPUT_DATA_PATH, 'wb') as f:
    pickle.dump(output_data, f)

print("\n[Success] Script 1 finished.")
print(f"All necessary data has been saved and is ready for a subsequent analysis script.")
