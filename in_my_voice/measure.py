"""Count habits in a text, to compare what the model writes with what you write. All rates are per 1,000 words."""
import re


def habits(text):
    text = text.replace('’', "'")
    words = max(1, len(re.findall(r"[A-Za-z']+", text)))
    sentences = [len(s.split()) for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()] or [0]
    rate = lambda pattern: round(1000 * len(re.findall(pattern, text, re.I)) / words, 1)
    return {'words': words, 'we': rate(r'\bwe\b'), 'you': rate(r'\byou\b'), 'I': round(1000 * len(re.findall(r'\bI\b', text)) / words, 1),
            'contractions': rate(r"\b\w+'(?:s|t|re|ll|ve|d|m)\b"), 'exclamation marks': rate(r'!'), 'semicolons': rate(r';'), 'brackets': rate(r'\('),
            'average sentence': round(sum(sentences) / len(sentences), 1),
            'sentences of 30+ words': f'{sum(n >= 30 for n in sentences) / len(sentences):.0%}',
            'sentences of 6 or fewer': f'{sum(n <= 6 for n in sentences) / len(sentences):.0%}'}


def compare(named_texts):
    """Print one column per text. named_texts = {'mine': '...', 'model': '...'}"""
    table = {name: habits(t) for name, t in named_texts.items()}
    keys = list(next(iter(table.values())))
    print(f"{'':28}" + ''.join(f'{name:>14}' for name in table))
    for key in keys:
        print(f'{key:28}' + ''.join(f'{str(table[name][key]):>14}' for name in table))
