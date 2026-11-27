"""Command line.

    in-my-voice pairs  DOCS_DIR  DATA_DIR           build training pairs from your own writing
    in-my-voice train  DATA_DIR  ADAPTERS_DIR       train; one adapter is saved per pass
    in-my-voice rewrite IN.json OUT.json            run the pipeline over a JSON list of paragraphs
    in-my-voice chat                                chat with a model of your choice, answered in the trained voice
    in-my-voice measure FILE [FILE ...]             count habits in one or more text files
"""
import argparse
import json
import os

from . import llm


def main():
    ap = argparse.ArgumentParser(prog='in-my-voice', description='Train a small model on your own writing, then rewrite an LLM\'s answers in your voice.')
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('pairs', help='build training pairs from a folder of your own writing')
    p.add_argument('docs'); p.add_argument('out'); p.add_argument('--model', help='OpenRouter model that writes the bland versions')
    p.add_argument('--held-back', type=float, default=0.1)
    p = sub.add_parser('train', help='train the adapter on your pairs')
    p.add_argument('data'); p.add_argument('out'); p.add_argument('--passes', type=int, default=3); p.add_argument('--lr', type=float, default=5e-5)
    for name in ('rewrite', 'chat'):
        p = sub.add_parser(name, help='rewrite paragraphs' if name == 'rewrite' else 'chat, answered in the trained voice')
        if name == 'rewrite':
            p.add_argument('src'); p.add_argument('out')
        p.add_argument('--model', help='OpenRouter model id; asked for if not given')
        p.add_argument('--adapter', default=None, help='path or Hugging Face id of the voice adapter')
        p.add_argument('--rounds', type=int, default=10); p.add_argument('--candidates', type=int, default=5)
        if name == 'chat':
            p.add_argument('--no-plain', action='store_true', help='do not print the plain answer first'); p.add_argument('--save', help='append every exchange to this file as JSON lines')
    p = sub.add_parser('measure', help='count habits in text files'); p.add_argument('files', nargs='+')
    a = ap.parse_args()

    if a.command == 'measure':
        from . import measure
        measure.compare({os.path.basename(f): open(f).read() for f in a.files})
    elif a.command == 'pairs':
        from . import pairs
        pairs.build(a.docs, a.out, llm.choose_model(a.model), a.held_back)
    elif a.command == 'train':
        from . import train
        train.train(os.path.join(a.data, 'train.json'), os.path.join(a.data, 'held.json'), a.out, a.passes, a.lr)
    else:
        model = llm.choose_model(a.model)                                   # asked before the voice model loads, which takes a while
        from . import pipeline, voice
        v = voice.Voice(a.adapter or voice.DEFAULT_ADAPTER)
        if a.command == 'chat':
            from . import chat
            chat.session(v, model, a.rounds, a.candidates, not a.no_plain, a.save)
        else:
            progress = lambda r, moved, total: print(f'round {r} of {a.rounds}: {moved} of {total} paragraphs changed', flush=True)
            result = pipeline.run(v, model, json.load(open(a.src)), a.rounds, a.candidates, on_round=progress)
            json.dump(result, open(a.out, 'w'), indent=1, ensure_ascii=False)
            for row in result['report']:
                print(f"paragraph {row['paragraph'] + 1}: {row['action']} (round {row['round']}, {row['verdict']})")


if __name__ == '__main__':
    main()
