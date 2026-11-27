"""Split a chat model's answer into prose paragraphs, which are rewritten, and everything else, which is passed through.
Code blocks, lists, tables, headings and very short lines are left exactly as they are: the voice model would mangle them."""
import re

PROTECTED = re.compile(r'^\s*(```|#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>)')


def blocks(answer, low=12):
    """[(kind, text)] where kind is 'prose' or 'keep', in the order they appear."""
    out, fence = [], None
    for chunk in re.split(r'\n\s*\n', answer.strip()):
        if fence is not None:                                               # inside a code block that contains blank lines
            fence.append(chunk)
            if chunk.rstrip().endswith('```'):
                out.append(('keep', '\n\n'.join(fence)))
                fence = None
            continue
        if chunk.lstrip().startswith('```') and chunk.count('```') % 2 == 1:
            fence = [chunk]
            continue
        lines = [l for l in chunk.split('\n') if l.strip()]
        prose = lines and not any(PROTECTED.match(l) for l in lines) and len(chunk.split()) >= low
        out.append(('prose', ' '.join(l.strip() for l in lines)) if prose else ('keep', chunk))
    if fence is not None:
        out.append(('keep', '\n\n'.join(fence)))
    return out


def join(kinds, rewritten):
    """Put the rewritten prose back between the untouched blocks."""
    prose = iter(rewritten)
    return '\n\n'.join(next(prose) if kind == 'prose' else text for kind, text in kinds)
