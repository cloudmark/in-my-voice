"""Build training pairs from your own writing: (bland paraphrase by a chat model, the paragraph you really wrote).

Put plain-text or Markdown files you wrote yourself in a folder. Use writing from before chat models existed if you can,
so that every word in it is known to be yours."""
import json
import os
import random
import re

from . import guards, llm

JUNK = re.compile(r'https?://|www\.|\[\^|^#|^\s*[-*|>]|```')


def paragraphs(folder, low=25, high=160):
    """Usable paragraphs from every .txt and .md file under `folder`, with near-copies counted once."""
    out, seen = [], set()
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            if not name.lower().endswith(('.txt', '.md', '.markdown')):
                continue
            text = open(os.path.join(root, name), errors='ignore').read()
            text = re.sub(r'```.*?```', '\n\n', text, flags=re.S)                         # code blocks are not prose
            for block in re.split(r'\n\s*\n', text):
                block = re.sub(r'\s+', ' ', block).strip()
                if len(block.split()) < low or JUNK.search(block):
                    continue
                for piece in ([block] if len(block.split()) <= high else guards.split_long(block)):
                    letters = sum(c.isalpha() or c == ' ' for c in piece) / len(piece)
                    if letters < 0.9 or not re.search(r'[.!?:]"?$', piece):               # mostly symbols, or cut off
                        continue
                    words = guards.WORDS.findall(piece.lower())
                    shingles = {' '.join(words[i:i + 5]) for i in range(len(words) - 4)}
                    if shingles and len(shingles & seen) / len(shingles) > 0.4:           # a draft of something already kept
                        continue
                    seen |= shingles
                    out.append({'source_file': name, 'target': piece})
    return out


def build(folder, out_dir, model, held_back=0.1, seed=7):
    """Paraphrase every paragraph and write train.json and held.json to `out_dir`. Resumable: finished pairs are kept."""
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, 'pairs-all.json')
    done = {p['target']: p for p in json.load(open(cache_path))} if os.path.exists(cache_path) else {}
    paras = paragraphs(folder)
    print(f'{len(paras)} usable paragraphs, {sum(len(p["target"].split()) for p in paras):,} words')
    pairs = []
    for k, para in enumerate(paras, 1):
        pair = done.get(para['target']) or {**para, 'source': llm.paraphrase(model, para['target'])}
        pairs.append(pair)
        if k % 20 == 0 or k == len(paras):
            json.dump(pairs, open(cache_path, 'w'), indent=1, ensure_ascii=False)
            print(f'  paraphrased {k} of {len(paras)}', flush=True)
    good = [p for p in pairs if p['source'] and p['source'] != p['target']
            and 0.65 <= len(p['source'].split()) / len(p['target'].split()) <= 1.5]
    random.Random(seed).shuffle(good)
    cut = max(1, round(len(good) * held_back))
    strip = lambda rows: [{'source': r['source'], 'target': r['target']} for r in rows]
    json.dump(strip(good[cut:]), open(os.path.join(out_dir, 'train.json'), 'w'), ensure_ascii=False)
    json.dump(strip(good[:cut]), open(os.path.join(out_dir, 'held.json'), 'w'), ensure_ascii=False)
    print(f'{len(good)} good pairs: {len(good) - cut} for training, {cut} held back. Written to {out_dir}/')
