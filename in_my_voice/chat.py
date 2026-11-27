"""A terminal chat. A chat model of your choice answers; the answer is then rewritten in the trained voice and checked.

    in-my-voice chat                     ask which model to use, then chat
    in-my-voice chat --model ID          skip the question
    in-my-voice chat --rounds 3          fewer rounds: faster, closer to the plain answer, more detectable

After every answer a short table of statistics is printed straight away: what the check did, how far the wording moved,
and how the plain answer and the rewrite compare on a few habits.

Commands inside the chat:  /plain  show the plain answer again    /report  how each paragraph fared    /stats  the table again    /quit
"""
import json
import time

from . import guards, llm, measure, pipeline, text

SYSTEM = ('Answer in plain, clear prose. Use full paragraphs for explanations. Keep every number, name and term exact. '
          'Use code blocks only for code and lists only where a list is clearly better.')


def statistics(voice, result):
    """A few numbers about one answer, as rows of (name, plain answer, rewrite)."""
    plain, final, report = result['original'], result['final'], result['report']
    count = lambda action: sum(r['action'] == action for r in report)
    mean = lambda values: sum(values) / len(values)
    a, b = measure.habits(' '.join(plain)), measure.habits(' '.join(final))
    rows = [('paragraphs', len(plain), f"{count('kept')} kept, {count('rolled back')} rolled back, {count('patched')} patched, {count('original kept')} left plain"),
            ('judged correct / blurred', '', f"{sum(r['verdict'] == 'ok' for r in report)} / {sum(r['verdict'] == 'minor' for r in report)}"),
            ('words shared with the plain answer', '1.00', f"{mean([guards.overlap(p, f) for p, f in zip(plain, final)]):.2f}"),
            ('surprise to the base model (higher reads less machine-like)', f'{mean(voice.surprise(plain)):.2f}', f'{mean(voice.surprise(final)):.2f}'),
            ('unevenness of sentence lengths', f'{mean([guards.burstiness(p) for p in plain]):.2f}', f'{mean([guards.burstiness(f) for f in final]):.2f}')]
    rows += [(key + (' per 1,000 words' if isinstance(a[key], float) and key != 'average sentence' else ''), a[key], b[key])
             for key in ('words', 'we', 'you', 'I', 'contractions', 'average sentence', 'sentences of 30+ words')]
    return rows


def by_round(voice, result):
    """The text after each round: [(round, words shared with the plain answer, surprise to the base model, unevenness)].
    Round 0 is the plain answer. Surprise is the local stand-in for a detector: machine text is the text a language model
    finds most predictable, so the number should rise as the rounds go on."""
    plain = result['original']; mean = lambda values: sum(values) / len(values)
    stages = [('0 (plain)', plain)] + [(str(r + 1), texts) for r, texts in enumerate(result['rounds'])] + [('checked', result['final'])]
    return [(name, mean([guards.overlap(p, t) for p, t in zip(plain, texts)]), mean(voice.surprise(texts)), mean([guards.burstiness(t) for t in texts]))
            for name, texts in stages]


def show_rounds(rows):
    low, high = min(r[2] for r in rows), max(r[2] for r in rows)
    print(f"{'round':>10}  {'words shared':>12}  {'surprise':>8}  {'uneven':>6}  less machine-like →")
    for name, shared, surprise, uneven in rows:
        bar = '█' * (1 + round(24 * (surprise - low) / (high - low))) if high > low else '█'
        print(f'{name:>10}  {shared:>12.2f}  {surprise:>8.2f}  {uneven:>6.2f}  {bar}')
    print('(surprise is a local stand-in for a detector, not a detector score: see the README)\n')


def show_statistics(rows):
    width = max(len(r[0]) for r in rows)
    print(f"{'':{width}}  {'plain':>10}  in my voice")
    for name, plain, mine in rows:
        print(f'{name:{width}}  {str(plain):>10}  {mine}')
    print()


def session(voice, model, rounds=10, candidates=5, show_plain=True, save=None):
    history, last = [{'role': 'system', 'content': SYSTEM}], None
    print(f'\nChat model: {model}\nVoice model loaded on {voice.device}. Each answer takes {rounds} rounds of rewriting. /quit to leave.\n')
    while True:
        try:
            question = input('you> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        if question in ('/quit', '/exit'):
            return
        if question == '/plain' and last:
            print('\n' + last['plain'] + '\n')
            continue
        if question == '/stats' and last:
            show_statistics(last['statistics']); show_rounds(last['by_round'])
            continue
        if question == '/report' and last:
            for row in last['report']:
                print(f"  paragraph {row['paragraph'] + 1}: {row['action']} (round {row['round']}, {row['verdict']}) {row['reason'] if row['action'] != 'kept' else ''}")
            print()
            continue
        history.append({'role': 'user', 'content': question})
        plain = llm.ask(model, history, max_tokens=1500, temperature=0.7)
        history.append({'role': 'assistant', 'content': plain})                # the conversation continues from the plain answer
        if show_plain:
            print('\n--- plain answer ---\n' + plain + '\n')
        kinds = text.blocks(plain)
        prose = [t for kind, t in kinds if kind == 'prose']
        if not prose:
            print('(nothing to rewrite: the answer has no prose paragraphs)\n')
            continue
        t0 = time.time()
        progress = lambda r, moved, total: print(f'  round {r} of {rounds}: {moved} of {total} paragraphs changed', flush=True)
        result = pipeline.run(voice, model, prose, rounds, candidates, on_round=progress)
        answer = text.join(kinds, result['final'])
        last = {'question': question, 'plain': plain, 'answer': answer, **result, 'statistics': statistics(voice, result), 'by_round': by_round(voice, result)}
        changed = sum(r['action'] != 'kept' for r in result['report'])
        print(f'\n--- in my voice ({time.time() - t0:.0f}s; {changed} of {len(prose)} paragraphs rolled back or patched; /report for details) ---\n' + answer + '\n')
        show_statistics(last['statistics']); show_rounds(last['by_round'])
        if save:
            with open(save, 'a') as f:
                f.write(json.dumps(last, ensure_ascii=False) + '\n')
