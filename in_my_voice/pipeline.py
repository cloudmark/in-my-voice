"""The pipeline: key terms, guarded rounds of rewriting, then a check of every paragraph against the original.

    1. key terms     chat model   the words a rewrite must not lose
    2. rewrite       voice model  several rounds; each candidate must pass the guards
    3. judge         chat model   every paragraph read against the original
    4. roll back     no model     a wrong paragraph goes back to its newest round that was not wrong
    5. patch         chat model   last resort: a few words changed; if that fails, the original paragraph is kept
"""
from . import guards, llm


def choose(voice, original, good):
    """Among candidates that passed the guards, the one with the best three ranks together: fewest words shared with the
    original, most surprising to the plain base model, most uneven sentence lengths."""
    if len(good) == 1:
        return good[0]
    keys = [[guards.overlap(original, c) for c in good],
            [-s for s in voice.surprise(good)],
            [-guards.burstiness(c) for c in good]]                          # lower is better in each list
    rank = lambda values: [sorted(values).index(v) for v in values]
    total = [sum(r) for r in zip(*(rank(v) for v in keys))]
    return good[total.index(min(total))]


def rewrite(voice, originals, terms, rounds=10, n=5, batch=12, on_round=None):
    """Guarded iterative rewriting. Returns every round: rounds[r][k] is paragraph k after round r + 1."""
    current, history = list(originals), []
    for r in range(rounds):
        moved = 0
        order = sorted(range(len(current)), key=lambda k: len(current[k]))  # similar lengths together
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            for k, cands in zip(idx, voice.candidates([current[k] for k in idx], n)):
                good = [c for c in cands if guards.passes(originals[k], terms[k], current[k], c)]
                if good:
                    current[k] = choose(voice, originals[k], good)
                    moved += 1
        history.append(list(current))
        if on_round:
            on_round(r + 1, moved, len(current))
    return history


def check(model, originals, history):
    """Judge each paragraph newest round first, roll back or patch the wrong ones. Returns (final texts, report)."""
    final, report = [], []
    for k, original in enumerate(originals):
        seen, pick, first = set(), None, None
        for r in range(len(history) - 1, -1, -1):
            candidate = history[r][k]
            if candidate in seen:
                continue
            seen.add(candidate)
            verdict, why = llm.judge(model, original, candidate)
            first = first or (verdict, why)
            if verdict != 'wrong':
                pick = (candidate, r + 1, verdict, 'kept' if r == len(history) - 1 else 'rolled back')
                break
        if pick is None:
            candidate = llm.patch(model, original, history[-1][k], first[1])
            verdict, why = llm.judge(model, original, candidate)
            pick = (candidate, len(history), verdict, 'patched') if verdict != 'wrong' else (original, 0, 'ok', 'original kept')
        final.append(pick[0])
        report.append({'paragraph': k, 'action': pick[3], 'round': pick[1], 'verdict': pick[2],
                       'last_round_verdict': first[0], 'reason': first[1], 'words_shared': round(guards.overlap(original, pick[0]), 3)})
    return final, report


def run(voice, model, paragraphs, rounds=10, n=5, on_round=None):
    """The whole pipeline over a list of plain paragraphs."""
    terms = [llm.key_terms(model, p) for p in paragraphs]
    history = rewrite(voice, paragraphs, terms, rounds, n, on_round=on_round)
    final, report = check(model, paragraphs, history)
    return {'original': paragraphs, 'terms': terms, 'rounds': history, 'final': final, 'report': report}
