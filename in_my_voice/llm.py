"""The chat model, reached through OpenRouter. It writes the plain answer, lists key terms and judges facts.
It never writes the final prose, except for a few words in the last-resort patch."""
import json
import os
import re
import urllib.request

API = 'https://openrouter.ai/api/v1'


def _key():
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key and os.path.exists('.env'):
        for line in open('.env'):
            if line.startswith('OPENROUTER_API_KEY='):
                key = line.split('=', 1)[1].strip().strip('"\'')
    if not key:
        raise SystemExit('Set OPENROUTER_API_KEY in the environment or in a .env file (see .env.example).')
    return key


def list_models():
    """Model ids OpenRouter offers, most recently added first."""
    data = json.load(urllib.request.urlopen(urllib.request.Request(API + '/models'), timeout=60))['data']
    return [m['id'] for m in sorted(data, key=lambda m: m.get('created', 0), reverse=True)]


def choose_model(preferred=None):
    """Ask on the terminal which model to use. Typing part of a name filters the list."""
    if preferred:
        return preferred
    models = list_models()
    shown = models[:15]
    while True:
        print('\nWhich model should write the plain answer?')
        for k, name in enumerate(shown, 1):
            print(f'  {k:>2}. {name}')
        answer = input('Number, or part of a name to search: ').strip()
        if answer.isdigit() and 1 <= int(answer) <= len(shown):
            return shown[int(answer) - 1]
        if answer in models:
            return answer
        found = [m for m in models if answer.lower() in m.lower()]
        shown = found[:15] if found else shown
        if not found:
            print('No model matches that.')


def ask(model, messages, max_tokens=2000, temperature=0.0):
    """One reply from the chat model. `messages` is a string or a list of {role, content}."""
    if isinstance(messages, str):
        messages = [{'role': 'user', 'content': messages}]
    body = json.dumps({'model': model, 'max_tokens': max_tokens, 'temperature': temperature, 'messages': messages}).encode()
    request = urllib.request.Request(API + '/chat/completions', body,
                                     {'Authorization': 'Bearer ' + _key(), 'Content-Type': 'application/json'})
    error = None
    for _ in range(4):
        try:
            content = json.load(urllib.request.urlopen(request, timeout=180))['choices'][0]['message']['content']
            if content:
                return content.strip()
        except Exception as e:                                              # network errors and empty replies are retried
            error = e
    raise RuntimeError(f'The chat model gave no answer ({error}).')


def ask_json(model, prompt, max_tokens=2000):
    """A reply parsed as JSON. Retries when the model wraps the JSON in prose that cannot be parsed."""
    text = ''
    for _ in range(4):
        text = ask(model, prompt, max_tokens)
        found = re.search(r'(\{.*\}|\[.*\])', text, re.S)
        if found:
            try:
                return json.loads(found.group(1))
            except ValueError:
                pass
    raise RuntimeError('The chat model gave no JSON: ' + text[:200])


def key_terms(model, paragraph):
    """Four to eight single words that carry the facts of the paragraph."""
    terms = ask_json(model, 'List the key terms of this paragraph: the technical terms, names and nouns that carry its facts, '
                            'such that a rewrite which dropped one would no longer state the same thing. Rules: 4 to 8 terms; '
                            'each term is ONE word copied exactly from the paragraph; no numbers; no common verbs or adjectives; '
                            'prefer the word least likely to have a synonym. Answer with a JSON list of strings only.\n\n'
                            'Paragraph:\n' + paragraph)
    return [w for w in terms if isinstance(w, str) and re.fullmatch(r"[A-Za-z][\w'-]*", w) and w.lower() in paragraph.lower()]


def judge(model, original, rewrite):
    """('ok' | 'minor' | 'wrong', one sentence of reason). Facts and completeness only, never style."""
    verdict = ask_json(model, 'Compare a REWRITE with its ORIGINAL paragraph. The rewrite is deliberately informal: ignore style, tone and '
                              'added chattiness. Judge the facts. Answer "ok" if it states the same facts; "minor" if it only blurs or drops '
                              'a small qualifier and would not mislead; "wrong" if it changes or reverses a fact, attributes something to the '
                              'wrong thing, invents a claim or reason the original does not make, has lost a key term so that a fact is no '
                              'longer stated, or contains a sentence that is missing its subject or opening word. Be strict.\n'
                              'Answer with JSON only: {"verdict": "ok" | "minor" | "wrong", "reason": "<one short sentence>"}\n\n'
                              'ORIGINAL:\n' + original + '\n\nREWRITE:\n' + rewrite)
    return verdict.get('verdict', 'wrong'), verdict.get('reason', '')


def patch(model, original, rewrite, reason):
    """Last resort: repair one factual problem by changing as few words as possible."""
    text = ask(model, 'Below are an ORIGINAL paragraph and a REWRITE of it in a casual personal voice. The rewrite has a factual problem: '
                      + reason + '\nFix ONLY that problem by changing, adding or removing as few words as possible. Keep every other word, '
                      'the casual voice and the punctuation exactly as they are. Do not polish anything. Output only the fixed rewrite.\n\n'
                      'ORIGINAL:\n' + original + '\n\nREWRITE:\n' + rewrite, 3000)
    return text.strip().strip('"')


def paraphrase(model, paragraph):
    """The bland version of one of the author's paragraphs, used as the input side of a training pair."""
    return ' '.join(ask(model, 'Paraphrase this paragraph in neutral, polished, textbook-style English. Keep every fact, name and term. '
                               'Similar length. Output only the paraphrase.\n\n' + paragraph, 800, temperature=0.3).split())
