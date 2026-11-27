"""A terminal chat. A chat model of your choice answers; the answer is then rewritten in the trained voice and checked.

    in-my-voice chat                     ask which model to use, then chat
    in-my-voice chat --model ID          skip the question
    in-my-voice chat --rounds 3          fewer rounds: faster, closer to the plain answer, more detectable

Commands inside the chat:  /plain  show the plain answer again    /report  how each paragraph fared    /quit
"""
import json
import time

from . import llm, pipeline, text

SYSTEM = ('Answer in plain, clear prose. Use full paragraphs for explanations. Keep every number, name and term exact. '
          'Use code blocks only for code and lists only where a list is clearly better.')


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
        last = {'question': question, 'plain': plain, 'answer': answer, **result}
        changed = sum(r['action'] != 'kept' for r in result['report'])
        print(f'\n--- in my voice ({time.time() - t0:.0f}s; {changed} of {len(prose)} paragraphs rolled back or patched; /report for details) ---\n' + answer + '\n')
        if save:
            with open(save, 'a') as f:
                f.write(json.dumps(last, ensure_ascii=False) + '\n')
