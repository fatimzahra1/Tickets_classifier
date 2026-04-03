"""
Support Ticket Classifier
==========================
Fine-tuned text classifier to categorise support tickets and route
them automatically to the right team — cutting average handle time.

Categories : Returns & Refunds | Shipping & Delivery
Dataset    : 15,000 synthetic support tickets (realistic overlapping language)
Backbone   : TF-IDF + Logistic Regression / GBM (runs on any machine)
             BERT fine-tuning block included at the bottom for GPU machines

Pipeline:
  1. Generate 15k realistic support tickets
  2. EDA — ticket volume, length, keyword analysis
  3. Preprocessing & TF-IDF feature extraction
  4. Train & evaluate multiple classifiers
  5. Routing simulation & handle-time uplift
  6. Save model & run live inference
  (7. BERT fine-tuning block — see bottom of file)

Usage:  python ticket_classifier.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re, os, joblib, warnings
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
N_TICKETS   = 15_000
PLOTS_DIR   = "plots_tickets"
MODEL_PATH  = "ticket_classifier.pkl"
CATEGORIES  = ["Returns & Refunds", "Shipping & Delivery"]

os.makedirs(PLOTS_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

plt.rcParams.update({
    "figure.facecolor":"#0e1117","axes.facecolor":"#0e1117",
    "axes.edgecolor":"#2a2d35","axes.labelcolor":"#c9cdd4",
    "text.color":"#c9cdd4","xtick.color":"#6b7280","ytick.color":"#6b7280",
    "grid.color":"#1e2029","grid.linestyle":"--","font.family":"monospace",
    "axes.spines.top":False,"axes.spines.right":False,
})
TEAL,PURPLE,CORAL,AMBER = "#00e5c0","#7c6ff7","#f472b6","#f59e0b"
COLORS = [TEAL, PURPLE]

# ─── 1. DATA GENERATION ───────────────────────────────────────────────────────
print("\n[1/6] Generating 15,000 synthetic support tickets...")

# Core vocabulary per category (used to inject signal realistically)
RETURN_PHRASES = [
    "want to return", "requesting a refund", "send it back", "return label",
    "money back", "charged twice", "wrong item", "not as described",
    "exchange or refund", "return window", "refund not received",
    "return process", "damaged on arrival", "partial refund", "cancel order",
]
SHIPPING_PHRASES = [
    "not arrived yet", "tracking not updating", "stuck in transit",
    "out for delivery", "wrong address", "delivery attempt failed",
    "package missing", "estimated delivery", "express shipping",
    "courier left", "lost in post", "customs hold", "shipped to wrong",
    "delivery window", "still processing",
]

OPENERS = [
    "Hi, I need help with my order #{order}.",
    "Hello, I am writing regarding order #{order}.",
    "To whom it may concern,",
    "Hi there,",
    "I am a customer and I have a problem.",
    "URGENT:",
    "I have been waiting for {days} days and need this resolved.",
    "This is my second time contacting you about order #{order}.",
    "",
]
CLOSERS = [
    " Please respond as soon as possible.",
    " I expect a response within 24 hours.",
    " This is very frustrating.",
    " Thank you for your help.",
    " I have been a loyal customer for years.",
    "",
    " Please help!",
    " I am very disappointed.",
]

def make_ticket(category):
    rng = np.random
    order  = rng.randint(100000, 999999)
    amount = rng.randint(10, 500)
    days   = rng.randint(1, 21)
    track  = "TRK" + str(rng.randint(1000000,9999999))

    opener = rng.choice(OPENERS)
    closer = rng.choice(CLOSERS)

    if category == "Returns & Refunds":
        phrase = rng.choice(RETURN_PHRASES)
        cores = [
            f"I would like to {phrase} for order #{order}.",
            f"The item I received is wrong. I need to {phrase}.",
            f"It has been {days} days and my {phrase} has not been processed.",
            f"I am trying to {phrase} but the portal is not working.",
            f"Order #{order}: {phrase}. The amount of ${amount} should come back to me.",
            f"Please help me {phrase}. The product quality is poor.",
            f"I accidentally ordered the wrong size. I want to {phrase}.",
            f"I was overcharged ${amount} on order #{order}. {phrase} please.",
            f"The seller is ignoring my request to {phrase} for order #{order}.",
            f"After {days} days I still have not received confirmation of my {phrase}.",
        ]
    else:
        phrase = rng.choice(SHIPPING_PHRASES)
        cores = [
            f"My order #{order} is {phrase} and I don't know what to do.",
            f"Tracking {track} shows {phrase} for {days} days now.",
            f"The package is {phrase}. Can someone look into this?",
            f"I paid for delivery but my parcel is {phrase}.",
            f"Order #{order} has been {phrase} since {days} days ago.",
            f"The courier says delivered but I see nothing. The parcel is {phrase}.",
            f"I urgently need order #{order}. It is {phrase} and I need it by tomorrow.",
            f"Please investigate — my shipment is {phrase}.",
            f"I have been tracking #{track} and it has been {phrase} for {days} days.",
            f"Why is my order #{order} {phrase}? I paid extra for fast delivery.",
        ]

    core = rng.choice(cores)
    body = f"{opener} {core}{closer}".strip()

    # Random noise: typos, caps, punctuation
    if rng.random() < 0.12:
        body = body.upper()
    if rng.random() < 0.08:
        body = body.replace("not", "nt").replace("have", "hav")
    if rng.random() < 0.07:
        body = body + "!!!"

    return body.strip()

records = []
per_cat = N_TICKETS // len(CATEGORIES)

for cat in CATEGORIES:
    for _ in range(per_cat):
        text = make_ticket(cat)
        hour_w = np.array([0.5,0.4,0.3,0.3,0.3,0.4,0.8,1.5,2.5,3.5,4.5,5.0,
                           5.0,4.5,4.0,4.5,4.0,3.5,3.0,2.5,2.0,1.5,1.0,0.7])
        hour_w /= hour_w.sum()
        hour     = int(np.random.choice(range(24), p=hour_w))
        channel  = np.random.choice(["email","chat","web_form","phone"],
                                     p=[0.45,0.30,0.15,0.10])
        priority = np.random.choice(["low","medium","high"], p=[0.50,0.35,0.15])
        handle   = max(5, int(np.random.normal(
                       18 if cat == "Returns & Refunds" else 22, 7)))
        records.append({
            "text": text, "category": cat, "hour": hour,
            "channel": channel, "priority": priority,
            "handle_time": handle,
            "word_count": len(text.split()),
            "char_count": len(text),
        })

df = pd.DataFrame(records).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
df.to_csv("support_tickets.csv", index=False)
print(f"      Total tickets  : {len(df):,}")
print(f"      Categories     : {df['category'].value_counts().to_dict()}")
print(f"      Avg word count : {df['word_count'].mean():.1f}")

# ─── 2. EDA ───────────────────────────────────────────────────────────────────
print("[2/6] Exploratory analysis...")

fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0e1117")
fig.suptitle("Support Ticket Dataset — Exploratory Analysis",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

ax = axes[0,0]
counts = df["category"].value_counts()
bars = ax.bar(counts.index, counts.values, color=COLORS, width=0.5)
ax.set_title("Ticket Volume by Category", color="#e8eaf0"); ax.set_ylabel("Count")
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+50,
            f"{int(b.get_height()):,}", ha="center", color="#e8eaf0", fontsize=11)

ax = axes[0,1]
hc = df.groupby("hour").size()
ax.plot(hc.index, hc.values, color=TEAL, lw=2)
ax.fill_between(hc.index, hc.values, alpha=0.15, color=TEAL)
ax.set_title("Ticket Volume by Hour", color="#e8eaf0")
ax.set_xlabel("Hour"); ax.set_ylabel("Tickets"); ax.grid(True, alpha=0.3)

ax = axes[0,2]
ch = df["channel"].value_counts()
ax.bar(ch.index, ch.values, color=[TEAL,PURPLE,CORAL,AMBER], width=0.5)
ax.set_title("Tickets by Channel", color="#e8eaf0"); ax.set_ylabel("Count")
ax.tick_params(axis="x", labelrotation=15)

ax = axes[1,0]
for i,(cat,grp) in enumerate(df.groupby("category")):
    ax.hist(grp["word_count"], bins=30, alpha=0.6, color=COLORS[i], label=cat, density=True)
ax.set_title("Word Count Distribution", color="#e8eaf0")
ax.set_xlabel("Words per Ticket"); ax.legend(fontsize=8)

ax = axes[1,1]
for i,(cat,grp) in enumerate(df.groupby("category")):
    ax.hist(grp["handle_time"], bins=25, alpha=0.6, color=COLORS[i], label=cat, density=True)
ax.set_title("Handle Time Distribution (mins)", color="#e8eaf0")
ax.set_xlabel("Minutes"); ax.legend(fontsize=8)

ax = axes[1,2]
piv = df.groupby(["category","priority"]).size().unstack(fill_value=0)
x = np.arange(len(piv.index)); w = 0.25
for j,pri in enumerate(["low","medium","high"]):
    if pri in piv.columns:
        ax.bar(x+j*w, piv[pri], width=w, color=[TEAL,PURPLE,CORAL][j], label=pri, alpha=0.85)
ax.set_xticks(x+w); ax.set_xticklabels(piv.index, rotation=10, fontsize=9)
ax.set_title("Priority by Category", color="#e8eaf0"); ax.set_ylabel("Count"); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/01_eda.png", dpi=150, bbox_inches="tight", facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/01_eda.png")

# ─── 3. PREPROCESSING ─────────────────────────────────────────────────────────
print("[3/6] Preprocessing text...")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"#\d+", " ordernumber ", text)
    text = re.sub(r"\$[\d,]+", " amount ", text)
    text = re.sub(r"\btrk\d+\b", " trackingnumber ", text)
    text = re.sub(r"\d+", " number ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
le = LabelEncoder()
df["label"] = le.fit_transform(df["category"])

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y)
print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ─── 4. TRAIN & EVALUATE ──────────────────────────────────────────────────────
print("[4/6] Training classifiers...")

models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=30000,
                                   sublinear_tf=True, min_df=2)),
        ("clf",   LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)),
    ]),
    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=20000, sublinear_tf=True)),
        ("clf",   RandomForestClassifier(n_estimators=200, max_depth=15,
                                          random_state=RANDOM_SEED, n_jobs=-1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=20000,
                                   sublinear_tf=True, min_df=2)),
        ("clf",   GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                              learning_rate=0.1, random_state=RANDOM_SEED)),
    ]),
}

results = {}
best_model_name, best_accuracy = None, 0

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:,1]
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    auc = roc_auc_score(y_test, y_prob)
    results[name] = {"pipeline":pipeline,"acc":acc,"f1":f1,"auc":auc,
                     "y_pred":y_pred,"y_prob":y_prob}
    print(f"      {name:<22} Acc={acc*100:.2f}%  F1={f1:.4f}  AUC={auc:.4f}")
    if acc > best_accuracy:
        best_accuracy, best_model_name = acc, name

print(f"\n      Best model: {best_model_name} ({best_accuracy*100:.2f}%)")
best = results[best_model_name]
print(f"\n{classification_report(y_test, best['y_pred'], target_names=le.classes_)}")

# Evaluation plots
fig, axes = plt.subplots(1,3, figsize=(16,5), facecolor="#0e1117")
fig.suptitle(f"Classifier Evaluation — {best_model_name}",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

ax = axes[0]
names = list(results.keys())
accs  = [results[n]["acc"]*100 for n in names]
bars  = ax.bar(names, accs, color=[TEAL,PURPLE,CORAL], width=0.5)
ax.set_ylim(min(accs)-3,100); ax.set_title("Model Accuracy", color="#e8eaf0")
ax.set_ylabel("Accuracy (%)"); ax.tick_params(axis="x",labelrotation=12)
for b,v in zip(bars,accs):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f"{v:.1f}%",
            ha="center", fontsize=10, color="#e8eaf0")
ax.grid(True, alpha=0.3, axis="y")

ax = axes[1]
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", ax=ax,
            cmap=sns.light_palette(TEAL, as_cmap=True),
            linecolor="#0e1117", linewidths=2,
            xticklabels=le.classes_, yticklabels=le.classes_)
ax.set_title("Confusion Matrix", color="#e8eaf0")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.tick_params(axis="x", labelrotation=15, labelsize=9)
ax.tick_params(axis="y", labelrotation=0,  labelsize=9)

ax = axes[2]
fpr,tpr,_ = roc_curve(y_test, best["y_prob"])
ax.plot(fpr,tpr,color=TEAL,lw=2,label=f"AUC={best['auc']:.3f}")
ax.plot([0,1],[0,1],color="#2a2d35",lw=1,linestyle="--")
ax.fill_between(fpr,tpr,alpha=0.08,color=TEAL)
ax.set_title("ROC Curve", color="#e8eaf0"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/02_evaluation.png", dpi=150, bbox_inches="tight", facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/02_evaluation.png")

# Top keywords
fig, axes = plt.subplots(1,2, figsize=(14,6), facecolor="#0e1117")
fig.suptitle("Top Discriminative Keywords per Category",
             fontsize=12, color="#e8eaf0", fontfamily="monospace")
lr_pipe = results["Logistic Regression"]["pipeline"]
vocab   = lr_pipe.named_steps["tfidf"].get_feature_names_out()
coefs   = lr_pipe.named_steps["clf"].coef_[0]
top_n   = 15
for ax, indices, color, cat in zip(
        axes, [np.argsort(coefs)[:top_n], np.argsort(coefs)[-top_n:][::-1]],
        [TEAL, PURPLE], le.classes_):
    words = vocab[indices]; vals = np.abs(coefs[indices])
    ax.barh(words[::-1], vals[::-1], color=color, height=0.6)
    ax.set_title(f"Top keywords → {cat}", color="#e8eaf0")
    ax.set_xlabel("Coefficient magnitude"); ax.grid(True,alpha=0.3,axis="x")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/03_keywords.png", dpi=150, bbox_inches="tight", facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/03_keywords.png")

# ─── 5. ROUTING SIMULATION ────────────────────────────────────────────────────
print("[5/6] Simulating routing & handle-time uplift...")

test_df = df.iloc[y_test.index].copy()
test_df["predicted_category"] = le.inverse_transform(best["y_pred"])
test_df["correct_route"]      = test_df["category"] == test_df["predicted_category"]

# Misrouted tickets take ~40% longer (wrong team, transfer overhead)
test_df["routed_handle_time"] = np.where(
    test_df["correct_route"], test_df["handle_time"], test_df["handle_time"] * 1.40)

avg_baseline = test_df["handle_time"].mean()
avg_routed   = test_df["routed_handle_time"].mean()
reduction    = (avg_baseline - avg_routed) / avg_baseline * 100

print(f"      Routing accuracy       : {test_df['correct_route'].mean()*100:.1f}%")
print(f"      Avg handle (baseline)  : {avg_baseline:.1f} min")
print(f"      Avg handle (AI-routed) : {avg_routed:.1f} min")
print(f"      Handle time reduction  : -{reduction:.1f}%")

fig, axes = plt.subplots(1,2, figsize=(13,5), facecolor="#0e1117")
fig.suptitle("Routing Simulation — Handle Time Uplift",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

ax = axes[0]
ax.hist(test_df["handle_time"],        bins=35, alpha=0.65, color=CORAL,
        label=f"Unrouted  ({avg_baseline:.1f} min avg)",  density=True)
ax.hist(test_df["routed_handle_time"], bins=35, alpha=0.65, color=TEAL,
        label=f"AI-Routed ({avg_routed:.1f} min avg)", density=True)
ax.set_title("Handle Time Distribution", color="#e8eaf0")
ax.set_xlabel("Minutes"); ax.set_ylabel("Density")
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

ax = axes[1]
bars = ax.bar(["Unrouted","AI-Routed"], [avg_baseline, avg_routed],
              color=[CORAL, TEAL], width=0.45)
ax.set_title(f"Avg Handle Time — {reduction:.1f}% Reduction", color="#e8eaf0")
ax.set_ylabel("Minutes")
for b,v in zip(bars,[avg_baseline,avg_routed]):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f"{v:.1f} min",
            ha="center", color="#e8eaf0", fontsize=12)
ax.set_ylim(0, max(avg_baseline,avg_routed)*1.2); ax.grid(True,alpha=0.3,axis="y")

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/04_handle_time.png", dpi=150, bbox_inches="tight", facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/04_handle_time.png")

# ─── 6. SAVE & INFERENCE ──────────────────────────────────────────────────────
print("[6/6] Saving model...")
joblib.dump({"pipeline": best["pipeline"], "label_encoder": le,
             "categories": list(le.classes_), "accuracy": best_accuracy}, MODEL_PATH)
print(f"      Saved: {MODEL_PATH}")

print(f"\n{'─'*62}")
print("  LIVE TICKET ROUTING — INFERENCE EXAMPLES")
print(f"{'─'*62}")

artifact = joblib.load(MODEL_PATH)
clf, enc = artifact["pipeline"], artifact["label_encoder"]

samples = [
    "I sent back my order 10 days ago and still haven't got my refund.",
    "My parcel is stuck in transit and tracking hasn't updated in 5 days.",
    "The product arrived completely broken. I want my money back.",
    "Delivery was supposed to arrive yesterday but no update on tracking.",
    "I need to return a damaged item — what is the return process?",
    "Package shows delivered but I never received it.",
    "How long does a refund take after I drop off the return?",
    "Courier attempted delivery but I was home. No card was left.",
]

print(f"\n  {'Ticket (truncated)':<55} {'→ Routed To':<25} Conf")
print(f"  {'─'*55} {'─'*25} {'─'*5}")
for t in samples:
    pred  = clf.predict([clean_text(t)])[0]
    label = enc.inverse_transform([pred])[0]
    prob  = clf.predict_proba([clean_text(t)])[0].max()
    print(f"  {t[:54]:<55} → {label:<25} {prob*100:.0f}%")

print(f"\n✓ Pipeline complete.")
print(f"   Model    : {MODEL_PATH}")
print(f"   Accuracy : {best_accuracy*100:.2f}%")
print(f"   Plots    : {PLOTS_DIR}/")

# ═══════════════════════════════════════════════════════════════════════════════
# BERT FINE-TUNING BLOCK — run on GPU / Google Colab
# ═══════════════════════════════════════════════════════════════════════════════

# ▼▼▼  SWAP THIS IN FOR BERT (requires GPU + transformers + torch)  ▼▼▼



from transformers import (DistilBertTokenizerFast,
    DistilBertForSequenceClassification, TrainingArguments, Trainer)
from datasets import Dataset
import torch
print(torch.__version__)

MODEL_NAME = "distilbert-base-uncased"
tokenizer  = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, 
                     padding="max_length", max_length=128)

train_ds = Dataset.from_dict({"text": X_train.tolist(), "label": y_train.tolist()})
test_ds  = Dataset.from_dict({"text": X_test.tolist(),  "label": y_test.tolist()})
train_ds = train_ds.map(tokenize, batched=True)
test_ds  = test_ds.map(tokenize,  batched=True)

bert_model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(CATEGORIES))

args = TrainingArguments(
    output_dir="./bert_tickets", num_train_epochs=3,
    per_device_train_batch_size=32, per_device_eval_batch_size=64,
    eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, learning_rate=2e-5,
    weight_decay=0.01, warmup_ratio=0.1, seed=RANDOM_SEED,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="weighted")}

Trainer(model=bert_model, args=args, train_dataset=train_ds,
        eval_dataset=test_ds, compute_metrics=compute_metrics).train()

bert_model.save_pretrained("./bert_tickets_final")
tokenizer.save_pretrained("./bert_tickets_final")
# Expected accuracy: ~94-96%
# ▲▲▲  END BERT BLOCK  ▲▲▲

