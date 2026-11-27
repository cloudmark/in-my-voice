"""Continue training the published adapter on your own pairs. One pass is usually the best one: watch the held-back loss."""
import json
import math
import os
import random
import time

import torch
from peft import PeftModel

from . import voice as V


def encode(tok, pair, device):
    """The loss counts only the author's paragraph and the closing tag, never the bland input."""
    a = tok(V.prompt(pair['source']))['input_ids']
    b = tok(pair['target'].strip() + '\n</target_text>')['input_ids'] + [tok.eos_token_id]
    ids, labels = (a + b)[:1024], ([-100] * len(a) + b)[:1024]
    return torch.tensor([ids], device=device), torch.tensor([labels], device=device)


def held_loss(model, data):
    model.eval()
    with torch.no_grad():
        losses = [model(input_ids=i, labels=l).loss.item() for i, l in data]
    model.train()
    return sum(losses) / len(losses)


def train(train_path, held_path, out_dir, passes=3, lr=5e-5, accumulate=4, start=V.START_ADAPTER, base=V.BASE, seed=0):
    device = V.device()
    tok = V.AutoTokenizer.from_pretrained(start, use_fast=True)
    model = PeftModel.from_pretrained(V.load_base(base, torch.float32), start, is_trainable=True).to(device)
    pairs, held = json.load(open(train_path)), json.load(open(held_path))
    data, test = [encode(tok, p, device) for p in pairs], [encode(tok, p, device) for p in held]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    steps = passes * math.ceil(len(data) / accumulate)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    print(f'{len(data)} training pairs, {len(test)} held back, {sum(p.numel() for p in params) / 1e6:.0f}M trainable values, device {device}')
    print(f'held-back loss before training: {held_loss(model, test):.4f}', flush=True)
    log, t0, rng = [], time.time(), random.Random(seed)
    model.train()
    for n in range(1, passes + 1):
        order = list(range(len(data)))
        rng.shuffle(order)
        running = 0.0
        for k, i in enumerate(order, 1):
            ids, labels = data[i]
            loss = model(input_ids=ids, labels=labels).loss
            (loss / accumulate).backward()
            running += loss.item()
            if k % accumulate == 0 or k == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        path = os.path.join(out_dir, f'pass-{n}')
        model.save_pretrained(path)
        tok.save_pretrained(path)
        entry = {'pass': n, 'train_loss': round(running / len(order), 4), 'held_loss': round(held_loss(model, test), 4), 'minutes': round((time.time() - t0) / 60)}
        log.append(entry)
        json.dump(log, open(os.path.join(out_dir, 'log.json'), 'w'), indent=1)
        print(f'pass {n}: training loss {entry["train_loss"]}, held-back loss {entry["held_loss"]}, {entry["minutes"]} minutes so far, saved to {path}', flush=True)
    best = min(log, key=lambda e: e['held_loss'])
    print(f'Lowest held-back loss: pass {best["pass"]} ({best["held_loss"]}). Use {os.path.join(out_dir, "pass-" + str(best["pass"]))}')
