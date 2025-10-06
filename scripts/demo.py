# scripts/demo.py
import requests
from textwrap import shorten

URL = "http://localhost:8000/predict"
samples = [
    "Absolutely love this keyboard! Works perfectly.",
    "Just another day... nothing special.",
    "Problem persists after the suggested fix. Really frustrating."
]
resp = requests.post(URL, json={"texts": samples}, timeout=10)
resp.raise_for_status()
items = resp.json()["items"]

print("\nDemo predictions\n" + "-"*60)
print(f"{'text':42} | {'label':8} | conf")
print("-"*60)
for txt, it in zip(samples, items):
    print(f"{shorten(txt, width=42):42} | {it['label']:8} | {it['confidence']:.3f}")
print("-"*60)