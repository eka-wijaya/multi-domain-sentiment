# src/data_gen.py
import os
import json
import random
import itertools
from pathlib import Path
from typing import List, Dict
import pandas as pd
import numpy as np

ARTIFACT_DIR = Path("artifacts")
DATA_DIR = ARTIFACT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = int(os.getenv("SEED", 42))
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

# ----- Label schema (fixed across the project) -----
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ----- Domain config -----
DOMAINS = ["reviews", "social", "support"]

# Smaller default = fast iteration; override with env var N_PER_DOMAIN
N_PER_DOMAIN = int(os.getenv("N_PER_DOMAIN", 300))  # total samples per domain (≈ balanced by class)

# ----- Synthetic building blocks -----
# Domain-specific templates & lexicons to create variation
TEMPLATES = {
    "reviews": {
        "positive": [
            "Absolutely love this {item}! {sent_pos} {emoji}",
            "Exceeded my expectations. {sent_pos} Highly recommended.",
            "Fantastic quality and value. {emoji} {sent_pos}",
        ],
        "neutral": [
            "It's okay. {sent_neu} Not great, not terrible.",
            "Average product. {sent_neu}",
            "Does the job as described. {sent_neu}",
        ],
        "negative": [
            "Very disappointed with this {item}. {sent_neg}",
            "Poor quality and not worth the price. {sent_neg} {emoji}",
            "Stopped working after a week. {sent_neg}",
        ],
        "items": ["headphones", "coffee maker", "backpack", "keyboard", "smartwatch", "vacuum"]
    },
    "social": {
        "positive": [
            "Today was awesome! {hashtag} {sent_pos} {emoji}",
            "Shoutout to everyone who made my day. {sent_pos}",
            "Feeling grateful rn {emoji} {hashtag} {sent_pos}",
        ],
        "neutral": [
            "Just another day. {hashtag} {sent_neu}",
            "Scrolling through the feed. {sent_neu}",
            "Nothing much to say tbh. {sent_neu}",
        ],
        "negative": [
            "Ugh, what a mess. {sent_neg} {emoji}",
            "Not feeling it today. {sent_neg}",
            "This app keeps crashing... {sent_neg} {hashtag}",
        ],
        "hashtags": ["#blessed", "#monday", "#tech", "#coffee", "#work", "#life"]
    },
    "support": {
        "positive": [
            "Issue resolved quickly by {agent}. {sent_pos}",
            "Great support experience, thanks {agent}! {emoji}",
            "Ticket closed; solution worked as expected. {sent_pos}",
        ],
        "neutral": [
            "Following up on ticket #{ticket}. {sent_neu}",
            "Waiting for an update regarding the request. {sent_neu}",
            "Acknowledged receipt of logs. {sent_neu}",
        ],
        "negative": [
            "Problem persists after the suggested fix. {sent_neg}",
            "Escalating ticket #{ticket}; outage ongoing. {sent_neg}",
            "No response from {agent} yet. {sent_neg} {emoji}",
        ],
        "agents": ["Alice", "Bob", "Charlie", "Dewi", "Eka", "Farah"]
    },
}

SENT_POS = [
    "Works perfectly", "Super fast", "Great experience", "Top notch", "Five stars", "Superb",
]
SENT_NEU = [
    "As expected", "Nothing special", "Standard", "Mediocre", "Acceptable", "Fine overall",
]
SENT_NEG = [
    "Really frustrating", "Terrible experience", "Not recommended", "Disappointing", "Waste of money",
]

EMOJIS = ["🙂", "😀", "😐", "🙁", "😑", "🔥", "✨", "🚀"]
MISSPELLS = {
    "great": ["gr8", "greaat", "greaat"],
    "okay": ["ok", "okayy"],
    "terrible": ["terribl", "terible"],
    "awesome": ["awesme", "awsome"],
}
URLS = ["http://example.com", "https://help.site/docs", "http://support.example.org"]
USER_HANDLES = ["@alice", "@bob", "@carol", "@dave"]

def maybe_misspell(text: str) -> str:
    for k, v in MISSPELLS.items():
        if random.random() < 0.15 and k in text.lower():
            text = text.replace(k, random.choice(v))
    return text

def maybe_noise(text: str, domain: str) -> str:
    # add common social/support noise: urls, mentions, extra punctuation, repeated chars
    if random.random() < 0.15:
        text += f" {random.choice(URLS)}"
    if random.random() < 0.15:
        text = f"{random.choice(USER_HANDLES)} {text}"
    if random.random() < 0.2:
        text = text.replace(".", "...")
    if random.random() < 0.2:
        text = text + ("!" * random.randint(1, 3))
    # occasional uppercase burst
    if random.random() < 0.1:
        text = text.upper()
    return text

def fill_template(domain: str, label: str) -> str:
    tmpl = random.choice(TEMPLATES[domain][label])

    # domain fields
    item = random.choice(TEMPLATES["reviews"]["items"])
    hashtag = random.choice(TEMPLATES["social"]["hashtags"])
    agent = random.choice(TEMPLATES["support"]["agents"])
    ticket = random.randint(1000, 9999)
    emoji = random.choice(EMOJIS)

    text = tmpl.format(
        item=item,
        hashtag=hashtag,
        agent=agent,
        ticket=ticket,
        emoji=emoji,
        sent_pos=random.choice(SENT_POS),
        sent_neu=random.choice(SENT_NEU),
        sent_neg=random.choice(SENT_NEG),
    )
    text = maybe_misspell(text)
    text = maybe_noise(text, domain)
    return text.strip()

def synthesize_domain(domain: str, n_samples: int) -> List[Dict]:
    # Balanced across labels as much as possible
    labels = ["positive", "neutral", "negative"]
    base = n_samples // 3
    remainder = n_samples - base * 3
    counts = {"positive": base, "neutral": base, "negative": base}
    for lab in itertools.islice(itertools.cycle(labels), remainder):
        counts[lab] += 1

    rows = []
    for lab, cnt in counts.items():
        for _ in range(cnt):
            text = fill_template(domain, lab)
            rows.append({
                "domain": domain,
                "text": text,
                "label_text": lab,
                "label": LABEL2ID[lab],
            })
    random.shuffle(rows)
    return rows

def main():
    all_rows: List[Dict] = []
    for d in DOMAINS:
        all_rows.extend(synthesize_domain(d, N_PER_DOMAIN))

    df = pd.DataFrame(all_rows)
    # Add unique id for traceability
    df.insert(0, "id", [f"ex_{i:05d}" for i in range(len(df))])

    # Save raw dataset
    raw_path = DATA_DIR / "raw.csv"
    df.to_csv(raw_path, index=False)

    # Save label mapping for downstream code
    label_map_path = DATA_DIR / "label_map.json"
    with open(label_map_path, "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)

    print(f"[data_gen] Wrote {len(df)} rows -> {raw_path}")
    print(df.groupby(["domain", "label_text"]).size())

if __name__ == "__main__":
    main()