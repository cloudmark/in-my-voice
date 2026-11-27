"""Plain checks on a rewritten paragraph. No model is involved: every check compares the candidate with the ORIGINAL
paragraph, never with the previous round, so small losses cannot add up over many rounds."""
import collections
import math
import re

WORDS = re.compile(r"[a-z']+")
BROKEN = re.compile(
    r"\b(a|an|the|of|with|between|using|and|to|was|is|in|for|by|from|called|named)\s+(of|and|or|with)\b"      # "a of 0.00005"
    r"|\b(a|an|the|of|with|between|using|and|to|in|for|by|from|called|named|was|is)\s*[.,;:!?](\s|$)"          # "with a cosine ."
    r"|\s[.,;:](\s|$)"                                                                                           # a space before punctuation
    r"|\(\s*\)|“\s*”"                                                                                            # empty brackets or quotes
    r"|\bbetween and\b", re.I)


def numbers(text):
    """Every number in the text, counted. A trailing full stop or comma is not part of the number."""
    return collections.Counter(re.sub(r'[,.]$', '', n) for n in re.findall(r'\d[\d,.]*', text))


def markup(text):
    """LaTeX commands and special characters, counted, so a rewrite cannot drop or invent one."""
    return collections.Counter(re.findall(r'\\[a-zA-Z]+\{[^{}]*\}|\\[a-zA-Z]+|[{}$&%#_^~]', text))


def broken(text):
    """True if the text shows the marks a dropped word leaves behind."""
    return bool(BROKEN.search(text))


def has_terms(terms, candidate):
    """The key terms must still be there. Only the first five letters are compared, so 'vocab' counts for 'vocabulary'.
    One term may be missing from a list of five or more."""
    low = candidate.lower()
    missing = sum(1 for w in terms if w.lower()[:5] not in low)
    return missing <= (1 if len(terms) >= 5 else 0)


def first_sentence(text):
    return re.split(r'(?<=[.!?:])\s+|\s+-\s+', text.strip(), maxsplit=1)[0].split()


def passes(original, terms, current, candidate):
    """True if the candidate may replace the current text of this paragraph."""
    if not candidate or candidate == current or '\n' in candidate:
        return False
    if original[0].isupper() and candidate[0].islower():                    # the opening word dropped out
        return False
    if len(first_sentence(original)) > 3 and (len(first_sentence(candidate)) <= 3
                                              or not re.search(r'[.!?:,;]', ' '.join(candidate.split()[:25]))):
        return False                                                        # a note-like opener, or no punctuation at all
    ratio = len(candidate.split()) / len(original.split())
    return (numbers(original) == numbers(candidate)
            and markup(original) == markup(candidate)
            and 0.75 <= ratio <= 1.35
            and original.count('?') == candidate.count('?')
            and (broken(original) or not broken(candidate))
            and has_terms(terms, candidate))


def overlap(a, b):
    """Share of words two texts have in common (an F1 over word counts): 1 if identical, 0 if nothing is shared."""
    A, B = collections.Counter(WORDS.findall(a.lower())), collections.Counter(WORDS.findall(b.lower()))
    both = sum((A & B).values())
    return 2 * both / (sum(A.values()) + sum(B.values())) if both else 0.0


def burstiness(text):
    """Spread of sentence lengths divided by their mean. People mix short and long sentences more than chat models do."""
    lengths = [len(s.split()) for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(lengths) < 2:
        return 0.0
    mean = sum(lengths) / len(lengths)
    return math.sqrt(sum((x - mean) ** 2 for x in lengths) / len(lengths)) / mean


def split_long(paragraph, cap=150, low=25, high=170):
    """A long paragraph as roughly equal runs of whole sentences, each between `low` and `high` words."""
    sentences = [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"(])', paragraph) if s.strip()]
    total = len(paragraph.split())
    parts = math.ceil(total / cap)
    out, current = [], []
    for sentence in sentences:
        current.append(sentence)
        if len(' '.join(current).split()) >= total / parts and len(out) < parts - 1:
            out.append(' '.join(current))
            current = []
    if current:
        out.append(' '.join(current))
    return [p for p in out if low <= len(p.split()) <= high]
