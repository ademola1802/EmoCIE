import sys
import os
import re
import emoji
import contractions
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizerFast, RobertaConfig, RobertaModel
from sklearn.metrics import precision_recall_fscore_support, f1_score
import pickle
from tqdm import tqdm
from collections import defaultdict

# Import libraries for cause extraction and metrics
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer, util
import nltk
import string

# ==============================================================================
# ========== SETUP AND CONFIGURATION ==========
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {device}")

# --- Configuration for Scalability ---
MODEL_SAVE_PATH = "best_roberta_classifier_no_neutral.pt"
INPUT_DATA_PATH = "roberta_test_set_outputs_no_neutral.pkl"
# --- NEW: Path to the VAD Lexicon ---
# Please ensure you have this file. It should be a Parquet file with 'word', 'valence', 'arousal', 'dominance' columns.
VAD_LEXICON_PATH = "vad_lexicon.parquet" # <--- IMPORTANT: SET THIS PATH

MAX_LENGTH = 256
MODEL_NAME = "roberta-base"
BATCH_SIZE = 16  # Key knob to tune based on VRAM/RAM.
NUM_SAMPLES_FOR_ANALYSIS = 10000 # Set to -1 to use all samples for causal/VAD analysis.

# --- NEW: VAD Weights (from source script) ---
W_VAL = 4.458   # weight for valence
W_AR  = 4.751   # weight for arousal
W_DOM = 3.362   # weight for dominance

# ==============================================================================
# ========== DATA & MODEL LOADING ==========
# ==============================================================================
print(f"[Info] Loading pre-computed data from '{INPUT_DATA_PATH}'...")
try:
    with open(INPUT_DATA_PATH, 'rb') as f:
        loaded_data = pickle.load(f)
    all_texts = loaded_data['texts']
    y_test = loaded_data['true_labels']
    y_pred_proba = loaded_data['predicted_probabilities']
    GE_taxonomy = loaded_data['ge_taxonomy']
    print(f"[Info] Data loaded successfully. Found {len(all_texts)} text samples.")
except FileNotFoundError:
    print(f"[Error] Input file not found: '{INPUT_DATA_PATH}'. Please run the prediction script first.")
    sys.exit()

with open(".../data/ekman_labels.txt", "r") as f:
    Ekman_taxonomy = [line.strip() for line in f.read().split("\n") if line.strip()]
if 'neutral' in Ekman_taxonomy: Ekman_taxonomy.remove('neutral')

# --- NEW: Load VAD lexicon for intensity ---
print(f"[Info] Loading VAD Lexicon from '{VAD_LEXICON_PATH}'...")
try:
    vad_df = pd.read_parquet(VAD_LEXICON_PATH)
    vad_df['word'] = vad_df['word'].str.lower()
    vad_df = vad_df.drop_duplicates(subset='word', keep='first')
    for col in ['valence', 'arousal', 'dominance']:
        vad_df[col] = pd.to_numeric(vad_df[col], errors='coerce')
    vad_dict = vad_df.set_index('word')[['valence', 'arousal', 'dominance']].to_dict('index')
    print(f"[Info] VAD Lexicon loaded successfully with {len(vad_dict)} unique words.")
except FileNotFoundError:
    print(f"[Error] VAD Lexicon not found at '{VAD_LEXICON_PATH}'. VAD intensity features will be skipped.")
    vad_dict = None
except Exception as e:
    print(f"[Error] Could not load VAD Lexicon: {e}. VAD intensity features will be skipped.")
    vad_dict = None


class RobertaForMultiLabel(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout_prob: float):
        super(RobertaForMultiLabel, self).__init__()
        config = RobertaConfig.from_pretrained(model_name, output_hidden_states=False, output_attentions=True, attn_implementation="eager")
        self.roberta = RobertaModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        nn.init.trunc_normal_(self.classifier.weight, std=config.initializer_range)
        if self.classifier.bias is not None: nn.init.zeros_(self.classifier.bias)
    def forward(self, input_ids, attention_mask, return_att=False):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask, output_attentions=return_att)
        pooled_output = outputs.pooler_output; dropped = self.dropout(pooled_output); logits = self.classifier(dropped)
        return (logits, outputs.attentions) if return_att else logits

print(f"[Info] Initializing model structure and loading weights from '{MODEL_SAVE_PATH}'...")
model = RobertaForMultiLabel(MODEL_NAME, num_labels=len(GE_taxonomy), dropout_prob=0.3)
try:
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device)); model.to(device); model.eval()
    print("[Info] Model weights loaded successfully.")
except FileNotFoundError:
    print(f"[Error] Model weights file not found: '{MODEL_SAVE_PATH}'."); model = None

tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME)
print("[Info] Initializing models for cause extraction (SBERT, KeyBERT)...")
sbert_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
kw_model = KeyBERT(model=sbert_model)
EMO_DEFS = { "admiration": "respectful approval", "amusement": "finding something funny", "anger": "strong displeasure", "annoyance": "irritated or bothered", "approval": "something is good", "caring": "kindness and concern", "confusion": "lack of understanding", "curiosity": "desire to learn more", "desire": "strong feeling of wanting", "disappointment": "sad because not as expected", "disapproval": "negative opinion", "disgust": "strong dislike", "embarrassment": "self-consciousness or shame", "excitement": "great enthusiasm", "fear": "unpleasant emotion by threat", "gratitude": "being thankful", "grief": "deep sorrow", "joy": "great happiness", "love": "intense deep affection", "nervousness": "anxious or apprehensive", "optimism": "hopefulness and confidence", "pride": "deep pleasure or satisfaction", "realization": "becoming aware of a fact", "relief": "reassurance after anxiety", "remorse": "deep regret or guilt", "sadness": "emotional pain", "surprise": "unexpected event" }

print("[Info] Pre-encoding emotion definitions for efficiency...")
EMO_PROTOS = {emotion: sbert_model.encode(f"{emotion}: {definition}", convert_to_tensor=True, normalize_embeddings=True) for emotion, definition in EMO_DEFS.items()}

# ==============================================================================
# ========== METRIC AND HELPER FUNCTIONS ==========
# ==============================================================================

# --- NEW: Helper functions for VAD Intensity Calculation ---
def standardize_text_for_vad(s):
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def tokenize_for_vad(text):
    return set(text.split())

def calculate_vad_intensity(tokens, vad_dictionary):
    if not vad_dictionary or not tokens:
        return 0.0
    
    # Euclidean distance from neutral (0,0,0) with weights
    def vad_distance(v, a, d):
        return np.sqrt((W_VAL * v)**2 + (W_AR * a)**2 + (W_DOM * d)**2)

    dists = [
        vad_distance(
            float(vad_dictionary[w]['valence']),
            float(vad_dictionary[w]['arousal']),
            float(vad_dictionary[w]['dominance'])
        )
        for w in tokens
        if w in vad_dictionary and all(pd.notnull(vad_dictionary[w][x]) for x in ['valence','arousal','dominance'])
    ]
    
    return float(np.mean(dists)) if dists else 0.0

def apply_piecewise_stretch(df, col_name='VAD_Intensity_Pct'):
    if col_name not in df.columns or df[col_name].isnull().all():
        df[f'{col_name}_Piecewise'] = 0.0
        return df
        
    vals = df[col_name].values
    minv, q25, q50, q75, maxv = np.min(vals), np.percentile(vals, 25), np.percentile(vals, 50), np.percentile(vals, 75), np.max(vals)

    def piecewise_transform(x):
        if x <= q25: return 25 * (x - minv) / (q25 - minv) if q25 > minv else (0 if x < q25 else 25)
        elif x <= q50: return 25 + 25 * (x - q25) / (q50 - q25) if q50 > q25 else (25 if x < q50 else 50)
        elif x <= q75: return 50 + 25 * (x - q50) / (q75 - q50) if q75 > q50 else (50 if x < q75 else 75)
        else: return 75 + 25 * (x - q75) / (maxv - q75) if maxv > q75 else (75 if x < maxv else 100)

    df[f'{col_name}_Piecewise'] = df[col_name].apply(piecewise_transform)
    return df

# --- Existing Helper Functions ---
def tune_class_thresholds(y_true, y_pred_probs):
    thresholds = [];
    for i in range(y_true.shape[1]):
        best_f1, best_t = 0, 0.5
        for t in np.arange(0.1, 0.99, 0.01):
            f1 = f1_score(y_true[:, i], (y_pred_probs[:, i] > t).astype(int), zero_division=0)
            if f1 > best_f1: best_f1, best_t = f1, t
        thresholds.append(best_t)
    return np.array(thresholds)
def apply_per_class_thresholds(y_pred_proba, thresholds): return (y_pred_proba > thresholds).astype(int)
def model_eval(y_true, y_pred_labels, emotions):
    precision, recall, f1 = [], [], []
    for i in range(len(emotions)):
        p, r, f1_s, _ = precision_recall_fscore_support(y_true[:, i], y_pred_labels[:, i], average="binary", zero_division=0)
        precision.append(round(p, 2)); recall.append(round(r, 2)); f1.append(round(f1_s, 2))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred_labels, average="macro", zero_division=0)
    precision.append(round(macro_p, 2)); recall.append(round(macro_r, 2)); f1.append(round(macro_f1, 2))
    df = pd.DataFrame({"Precision": precision, "Recall": recall, "F1": f1}, index=emotions + ["MACRO-AVERAGE"])
    return df
def GE_to_Ekman(GE_labels, ge_taxonomy, ekman_taxonomy):
    df_GE = pd.DataFrame(GE_labels, columns=ge_taxonomy)
    df_Ekman = pd.DataFrame(0, index=np.arange(len(GE_labels)), columns=ekman_taxonomy)
    ekman_joy = [lbl for lbl in ["joy","amusement","approval","excitement","gratitude","love","optimism","relief","pride","admiration","desire","caring"] if lbl in ge_taxonomy]
    ekman_sadness = [lbl for lbl in ["sadness","disappointment","embarrassment","grief","remorse"] if lbl in ge_taxonomy]
    ekman_anger = [lbl for lbl in ["anger","annoyance","disapproval"] if lbl in ge_taxonomy]
    ekman_fear = [lbl for lbl in ["fear","nervousness"] if lbl in ge_taxonomy]
    ekman_surprise = [lbl for lbl in ["surprise","realization","confusion","curiosity"] if lbl in ge_taxonomy]
    if ekman_anger: df_Ekman["anger"] = (df_GE[ekman_anger].sum(axis=1) >= 1).astype(int)
    if "disgust" in ge_taxonomy: df_Ekman["disgust"] = (df_GE["disgust"] >= 1).astype(int)
    if ekman_fear: df_Ekman["fear"] = (df_GE[ekman_fear].sum(axis=1) >= 1).astype(int)
    if ekman_joy: df_Ekman["joy"] = (df_GE[ekman_joy].sum(axis=1) >= 1).astype(int)
    if ekman_sadness: df_Ekman["sadness"] = (df_GE[ekman_sadness].sum(axis=1) >= 1).astype(int)
    if ekman_surprise: df_Ekman["surprise"] = (df_GE[ekman_surprise].sum(axis=1) >= 1).astype(int)
    return df_Ekman.values
def evaluate_by_sentiment_macro(y_true, y_pred, ge_taxonomy):
    sentiment_mapping = {
        "Positive": ["admiration","amusement","approval","caring","desire","excitement","gratitude","joy","love","optimism","pride","relief"],
        "Negative": ["anger","annoyance","disappointment","disapproval","disgust","embarrassment","fear","grief","nervousness","remorse","sadness"],
        "Ambiguous": ["confusion","curiosity","realization","surprise"]
    }
    sentiment_results = {}
    for sentiment, emotion_list in sentiment_mapping.items():
        group_precisions, group_recalls, group_f1s = [], [], []
        group_indices = {emo: ge_taxonomy.index(emo) for emo in emotion_list if emo in ge_taxonomy}
        if not group_indices: continue
        for emo, idx in group_indices.items():
            p, r, f1, _ = precision_recall_fscore_support(y_true[:, idx], y_pred[:, idx], average="binary", zero_division=0)
            group_precisions.append(p); group_recalls.append(r); group_f1s.append(f1)
        sentiment_results[sentiment] = {
            "Precision": round(np.mean(group_precisions), 2),
            "Recall": round(np.mean(group_recalls), 2),
            "F1-Score": round(np.mean(group_f1s), 2)
        }
    return pd.DataFrame.from_dict(sentiment_results, orient="index")
def extract_cause(raw_text, emotion):
    text_to_process = raw_text.lower()
    if not text_to_process: return ""
    candidates = kw_model.extract_keywords(text_to_process, keyphrase_ngram_range=(2, 2), top_n=10, stop_words="english", use_mmr=True, diversity=0.3)
    if not candidates: return ""
    emo_proto = EMO_PROTOS.get(emotion);
    if emo_proto is None: return ""
    best_score, best_cause = -1, ""
    candidate_phrases = [c[0] for c in candidates]
    candidate_embs = sbert_model.encode(candidate_phrases, convert_to_tensor=True, normalize_embeddings=True)
    for i, phrase in enumerate(candidate_phrases):
        sim = util.cos_sim(candidate_embs[i], emo_proto).item()
        if sim > best_score: best_score, best_cause = sim, phrase
    return best_cause
def comprehensiveness_by_word_removal(model, tokenizer, text, emo_idx, cause_phrase, orig_prob):
    if not cause_phrase or orig_prob == 0: return 0.0
    words_to_remove = cause_phrase.split()
    text_with_words_removed = text
    for word in words_to_remove:
        pattern = r'\b' + re.escape(word) + r'\b'
        text_with_words_removed = re.sub(pattern, "", text_with_words_removed, count=1, flags=re.IGNORECASE)
    text_with_words_removed = re.sub(r'\s+', ' ', text_with_words_removed).strip()
    with torch.no_grad():
        new_enc = tokenizer(text_with_words_removed, add_special_tokens=True, max_length=MAX_LENGTH, truncation=True, padding="max_length", return_tensors="pt")
        new_logits = model(new_enc["input_ids"].to(device), new_enc["attention_mask"].to(device))
        new_probs = torch.sigmoid(new_logits).cpu().numpy()[0]
    return max(0, (orig_prob - new_probs[emo_idx]) / orig_prob if orig_prob > 1e-6 else 0.0)
def sufficiency(model, tokenizer, text, emo_idx, cause_phrase):
    if not cause_phrase: return 0.0
    tokens = tokenizer(cause_phrase, add_special_tokens=True, max_length=MAX_LENGTH, truncation=True, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        logits = model(tokens["input_ids"].to(device), tokens["attention_mask"].to(device))
        probs = torch.sigmoid(logits).cpu().numpy()[0]
    return float(probs[emo_idx])
def intensity_score_weighted(text, cause_phrase, emotion):
    if not cause_phrase: return 0.0
    embeddings = sbert_model.encode([text, cause_phrase], convert_to_tensor=True, normalize_embeddings=True)
    emb_text, emb_cause = embeddings[0], embeddings[1]
    emb_emo = EMO_PROTOS.get(emotion)
    if emb_emo is None: return 0.0
    sim_ct = util.cos_sim(emb_cause, emb_text).item(); sim_ce = util.cos_sim(emb_cause, emb_emo).item(); sim_te = util.cos_sim(emb_text, emb_emo).item()
    return float((1.0 * sim_ct + 2.0 * sim_ce + 2.0 * sim_te) / 5.0)

def calculate_global_causal_metrics(df: pd.DataFrame):
    per_emotion_results = {}
    all_comp_scores, all_suff_scores = [], []
    exploded_df = df.explode('Emotions').dropna(subset=['Emotions'])
    for emo, group in exploded_df.groupby('Emotions'):
        comp_scores = [d.get(emo, {}).get('comprehensiveness', 0.0) for d in group['Metrics']]
        suff_scores = [d.get(emo, {}).get('sufficiency', 0.0) for d in group['Metrics']]
        all_comp_scores.extend(comp_scores)
        all_suff_scores.extend(suff_scores)
        per_emotion_results[emo] = {'Avg Comprehensiveness': np.mean(comp_scores), 'Avg Sufficiency': np.mean(suff_scores)}
    results_df = pd.DataFrame.from_dict(per_emotion_results, orient='index')
    global_avg_comp = np.mean(all_comp_scores) if all_comp_scores else 0.0
    global_avg_suff = np.mean(all_suff_scores) if all_suff_scores else 0.0
    results_df.loc['-- GLOBAL AVERAGE --'] = [global_avg_comp, global_avg_suff]
    return results_df

def evaluate_intensity_vs_confidence_quadrants(df, quantile_threshold=0.75):
    intensity_scores, confidence_scores = [], []
    for metrics_dict in df["Metrics"]:
        for emo_metrics in metrics_dict.values():
            if "intensity_weighted" in emo_metrics and "model_confidence" in emo_metrics:
                intensity_scores.append(emo_metrics["intensity_weighted"])
                confidence_scores.append(emo_metrics["model_confidence"])
    if len(intensity_scores) < 4: return None
    intensity_thresh = np.quantile(intensity_scores, quantile_threshold); confidence_thresh = np.quantile(confidence_scores, quantile_threshold)
    counts = {"High_Intensity_High_Confidence": 0, "High_Intensity_Low_Confidence": 0, "Low_Intensity_High_Confidence": 0, "Low_Intensity_Low_Confidence": 0}
    for intensity, confidence in zip(intensity_scores, confidence_scores):
        if intensity >= intensity_thresh and confidence >= confidence_thresh: counts["High_Intensity_High_Confidence"] += 1
        elif intensity >= intensity_thresh and not confidence >= confidence_thresh: counts["High_Intensity_Low_Confidence"] += 1
        elif not intensity >= intensity_thresh and confidence >= confidence_thresh: counts["Low_Intensity_High_Confidence"] += 1
        else: counts["Low_Intensity_Low_Confidence"] += 1
    total = len(intensity_scores)
    percentages = {key: round((value / total) * 100, 2) for key, value in counts.items()}
    results_df = pd.DataFrame.from_dict(percentages, orient='index', columns=['Percentage']); results_df['Count'] = counts.values()
    return results_df, intensity_thresh, confidence_thresh
class TextDataset(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx): return self.texts[idx]

# ==============================================================================
# ========== CORE PROCESSING LOGIC (REFACTORED FOR SCALABILITY) ==========
# ==============================================================================
def process_in_batches(dataset, model, tokenizer, thresholds, vad_lexicon):
    if model is None: 
        print("[Error] Model not loaded. Cannot run analysis.")
        return pd.DataFrame()

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    # MODIFIED: Add VAD intensity and max confidence to the results dict
    results_by_text = defaultdict(lambda: {
        "Emotions": [], "Causes": {}, "Metrics": {}, 
        "VAD_Intensity_Raw": 0.0, "Max_Confidence": 0.0
    })

    for batch_texts in tqdm(dataloader, desc="Processing Batches for Analysis"):
        encoding = tokenizer(batch_texts, add_special_tokens=True, max_length=MAX_LENGTH, truncation=True, padding="max_length", return_attention_mask=True, return_tensors="pt")
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():
            logits_tensor = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits_tensor).cpu().numpy()
        
        labels_bin = apply_per_class_thresholds(probs, thresholds)

        for i, original_text in enumerate(batch_texts):
            # --- NEW: VAD Intensity Calculation ---
            # This is calculated for every text, regardless of predicted emotion.
            if vad_lexicon:
                clean_text_for_vad = standardize_text_for_vad(original_text)
                tokens_for_vad = tokenize_for_vad(clean_text_for_vad)
                raw_vad_score = calculate_vad_intensity(tokens_for_vad, vad_lexicon)
                results_by_text[original_text]["VAD_Intensity_Raw"] = raw_vad_score
            
            # Store max confidence for the text
            results_by_text[original_text]["Max_Confidence"] = np.max(probs[i])
            
            # --- Causal Analysis (Existing Logic) ---
            emo_indices = np.where(labels_bin[i] == 1)[0]
            if not emo_indices.any():
                continue # No emotions detected above threshold
            
            for emo_idx in emo_indices:
                emotion = GE_taxonomy[emo_idx]
                model_confidence = probs[i, emo_idx]
                cause = extract_cause(original_text, emotion)
                comp = comprehensiveness_by_word_removal(model, tokenizer, original_text, emo_idx, cause, model_confidence)
                suff = sufficiency(model, tokenizer, original_text, emo_idx, cause)
                intensity_w = intensity_score_weighted(original_text, cause, emotion)

                results_by_text[original_text]["Emotions"].append(emotion)
                results_by_text[original_text]["Causes"][emotion] = cause
                results_by_text[original_text]["Metrics"][emotion] = {
                    "comprehensiveness": comp, "sufficiency": suff,
                    "intensity_weighted": intensity_w, "model_confidence": model_confidence
                }

    final_results = [{"Text": text, **data} for text, data in results_by_text.items()]
    return pd.DataFrame(final_results)

# ==============================================================================
# ========== MAIN EXECUTION BLOCK ==========
# ==============================================================================
if __name__ == "__main__":
    # --- Part 1: Full Performance Evaluation ---
    print("\n" + "="*80)
    print("--- Part 1: Evaluating Performance on Test Set (No-Neutral Model) ---")
    print("="*80)
    print("\n[Info] Tuning per-class thresholds on the full test set...")
    per_class_thresholds = tune_class_thresholds(y_test, y_pred_proba)
    print("\n[Per-class optimal thresholds]:\n", np.round(per_class_thresholds, 2))
    y_pred_labels_opt = apply_per_class_thresholds(y_pred_proba, per_class_thresholds)
    print("\n[Evaluation on test | per-class thresholds]")
    print(model_eval(y_test, y_pred_labels_opt, GE_taxonomy))
    y_pred_labels_opt_h = y_pred_labels_opt.copy()
    for i in range(len(y_pred_labels_opt_h)):
        if y_pred_labels_opt_h[i].sum() == 0: y_pred_labels_opt_h[i, np.argmax(y_pred_proba[i])] = 1
    print("\n[Evaluation (highest-proba fallback)]")
    print(model_eval(y_test, y_pred_labels_opt_h, GE_taxonomy))
    y_test_Ekman = GE_to_Ekman(y_test, GE_taxonomy, Ekman_taxonomy)
    y_pred_labels_Ekman_h = GE_to_Ekman(y_pred_labels_opt_h, GE_taxonomy, Ekman_taxonomy)
    print("\n[Ekman evaluation (highest-proba fallback)]")
    print(model_eval(y_test_Ekman, y_pred_labels_Ekman_h, Ekman_taxonomy))
    print("\n" + "-"*40)
    df_sentiment_macro = evaluate_by_sentiment_macro(y_test, y_pred_labels_opt, GE_taxonomy)
    print("[Macro-Averaged Performance by Sentiment Group]")
    print(df_sentiment_macro)
    print("-"*40)

    # --- Part 2: Scalable Causal & VAD Analysis ---
    print("\n" + "="*80)
    print(f"--- Part 2: Causal & VAD Analysis on {NUM_SAMPLES_FOR_ANALYSIS} Samples (Batched) ---")
    print("="*80)
    if NUM_SAMPLES_FOR_ANALYSIS > 0 and NUM_SAMPLES_FOR_ANALYSIS < len(all_texts):
        texts_to_analyze = all_texts[:NUM_SAMPLES_FOR_ANALYSIS]
    else: texts_to_analyze = all_texts
    
    analysis_dataset = TextDataset(texts_to_analyze)
    df_analysis = process_in_batches(analysis_dataset, model, tokenizer, per_class_thresholds, vad_dict)
    print(f"\n[Info] Analysis complete. Processed {len(df_analysis)} unique texts.")

    # --- NEW: Post-processing for VAD intensity ---
    if vad_dict and not df_analysis.empty:
        print("\n[Info] Post-processing VAD intensity scores (scaling and piecewise transformation)...")
        # Scale intensity to 0-100%
        min_int, max_int = df_analysis["VAD_Intensity_Raw"].min(), df_analysis["VAD_Intensity_Raw"].max()
        if max_int > min_int:
            df_analysis["VAD_Intensity_Pct"] = ((df_analysis["VAD_Intensity_Raw"] - min_int) / (max_int - min_int) * 100)
        else:
            df_analysis["VAD_Intensity_Pct"] = 0.0
        
        # Apply piecewise linear transformation
        df_analysis = apply_piecewise_stretch(df_analysis, col_name='VAD_Intensity_Pct')
        print("[Info] VAD post-processing complete.")

    if not df_analysis.empty:
        print(f"\n[Sample Predictions with Causes & Metrics (showing first 5 of {len(df_analysis)})]")
        for _, row in df_analysis.head(5).iterrows():
            print(f"\nText: {row['Text']}")
            print(f"  - Emotions: {row['Emotions']}")
            if vad_dict: print(f"  - VAD Piecewise Intensity: {row.get('VAD_Intensity_Pct_Piecewise', 0.0):.2f}%")
            if not row['Emotions']: 
                print("    - No emotion detected (interpreted as neutral).")
                continue
            for emo in row["Emotions"]:
                cause = row["Causes"].get(emo, "―")
                metrics = row["Metrics"].get(emo, {})
                comp = metrics.get("comprehensiveness", 0.0); suff = metrics.get("sufficiency", 0.0); inten_w = metrics.get("intensity_weighted", 0.0)
                print(f"    - Cause for '{emo}': '{cause}'")
                print(f"      Comp: {comp:.4f} | Suff: {suff:.4f} | Weighted Intensity: {inten_w:.4f}")

    # --- Part 3: Global Causal Metrics ---
    if not df_analysis.empty:
        df_global_metrics = calculate_global_causal_metrics(df_analysis)
        print("\n" + "="*80)
        print("--- Part 3: Global Causal Metric Averages (Per Emotion & Overall) ---")
        print("="*80)
        print(df_global_metrics.round(4))

    # --- Part 4: S-BERT Intensity vs. Confidence Quadrant Analysis ---
    if not df_analysis.empty:
        analysis_results = evaluate_intensity_vs_confidence_quadrants(df_analysis, quantile_threshold=0.75)
        if analysis_results:
            quadrant_df, i_thresh, c_thresh = analysis_results
            print("\n" + "="*80)
            print("--- Part 4: S-BERT Weighted Intensity vs. Confidence Quadrant Analysis ---")
            print("="*80)
            print("\n[Info] This analysis tests if high S-BERT-based intensity emotions correspond to high-confidence predictions.")
            print(f"       'High' is defined as being in the top 25% (>= 75th percentile).")
            print(f"       S-BERT Intensity Threshold: {i_thresh:.4f} | Confidence Threshold: {c_thresh:.4f}\n")
            print(quadrant_df)

    # --- NEW: Part 5: VAD Intensity Analysis and Quadrants ---
    if vad_dict and not df_analysis.empty and 'VAD_Intensity_Pct_Piecewise' in df_analysis.columns:
        print("\n" + "="*80)
        print("--- Part 5: VAD-Based Intensity Analysis ---")
        print("="*80)

        # Top and Bottom 5 samples by VAD intensity
        print("\n🔥 Top 5 highest VAD intensity texts:")
        top5 = df_analysis.sort_values("VAD_Intensity_Pct_Piecewise", ascending=False).head(5)
        for _, row in top5.iterrows():
            print(f"Text: {row['Text']}\n → VAD Piecewise Intensity: {row['VAD_Intensity_Pct_Piecewise']:.1f}%\n")
        
        print("\n❄️ Top 5 lowest VAD intensity texts:")
        bottom5 = df_analysis.sort_values("VAD_Intensity_Pct_Piecewise", ascending=True).head(5)
        for _, row in bottom5.iterrows():
            print(f"Text: {row['Text']}\n → VAD Piecewise Intensity: {row['VAD_Intensity_Pct_Piecewise']:.1f}%\n")
        
        # Quadrant analysis for VAD Intensity vs. MAX Model Confidence
        intensity_thresh = df_analysis['VAD_Intensity_Pct_Piecewise'].quantile(0.75)
        confidence_thresh = df_analysis['Max_Confidence'].quantile(0.75)
        
        df_analysis['VAD_Quadrant'] = 'Low_Intensity_Low_Confidence'
        df_analysis.loc[(df_analysis['VAD_Intensity_Pct_Piecewise'] >= intensity_thresh) & (df_analysis['Max_Confidence'] >= confidence_thresh), 'VAD_Quadrant'] = 'High_Intensity_High_Confidence'
        df_analysis.loc[(df_analysis['VAD_Intensity_Pct_Piecewise'] >= intensity_thresh) & (df_analysis['Max_Confidence'] < confidence_thresh), 'VAD_Quadrant'] = 'High_Intensity_Low_Confidence'
        df_analysis.loc[(df_analysis['VAD_Intensity_Pct_Piecewise'] < intensity_thresh) & (df_analysis['Max_Confidence'] >= confidence_thresh), 'VAD_Quadrant'] = 'Low_Intensity_High_Confidence'
        
        counts = df_analysis['VAD_Quadrant'].value_counts()
        percentages = (counts / len(df_analysis) * 100).round(2)
        quadrant_df_vad = pd.DataFrame({'Percentage': percentages, 'Count': counts})

        print("\n\n--- VAD Intensity vs. Max Confidence Quadrant Analysis ---")
        print("\n[Info] This analysis tests if texts with high VAD intensity correspond to high-confidence predictions (max probability).")
        print(f"       'High' is defined as being in the top 25% (>= 75th percentile).")
        print(f"       VAD Intensity Threshold: {intensity_thresh:.4f} | Max Confidence Threshold: {confidence_thresh:.4f}\n")
        print(quadrant_df_vad)

        # Print samples from each VAD quadrant
        print("\n--- Example Texts from Each VAD Quadrant ---")
        for quad in quadrant_df_vad.index:
            quad_df = df_analysis[df_analysis['VAD_Quadrant'] == quad]
            n = min(3, len(quad_df))
            print(f"\n--- {quad} ({n} example{'s' if n != 1 else ''}) ---")
            if n == 0:
                print("No examples found.")
                continue
            for _, row in quad_df.sample(n, random_state=42).iterrows():
                print(f"Text: {row['Text']}")
                print(f"  VAD Intensity: {row['VAD_Intensity_Pct_Piecewise']:.2f}%")
                print(f"  Max Confidence: {row['Max_Confidence']:.2f}\n")


    print("\n[Success] Unified script finished.")
