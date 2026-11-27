from in_my_voice import guards, text

ORIG = 'The settings follow the paper: a learning rate of 0.00005 with a cosine schedule, a warm-up over the first 3% of steps, and an effective batch of 4 examples.'
TERMS = ['settings', 'cosine', 'schedule', 'batch', 'examples']


def ok(candidate):
    return guards.passes(ORIG, TERMS, ORIG, candidate)


def test_a_faithful_rewrite_passes():
    assert ok('So the settings are as in the paper, a learning rate of 0.00005 on a cosine schedule, warm-up for the first 3% of steps and an effective batch of 4 examples.')


def test_a_changed_number_fails():
    assert not ok('So the settings are as in the paper, a learning rate of 0.0005 on a cosine schedule, warm-up for the first 3% of steps and an effective batch of 4 examples.')


def test_an_added_number_fails():
    assert not ok('So the 2 settings are as in the paper, a learning rate of 0.00005 on a cosine schedule, warm-up for the first 3% of steps and an effective batch of 4 examples.')


def test_a_hole_fails():
    assert not ok('I will be using the settings of the paper, a of 0.00005 with a cosine schedule, warm-up for the first 3% of steps and an effective batch of 4 examples.')
    assert guards.broken('I will be using a of 0.00005 with a cosine .')


def test_a_dropped_opening_word_fails():
    assert not ok('are as in the paper the settings, a learning rate of 0.00005 on a cosine schedule, warm-up for the first 3% of steps and a batch of 4 examples.')


def test_a_note_like_opener_fails():
    assert not ok('Settings. As in the paper, a learning rate of 0.00005 on a cosine schedule, warm-up for the first 3% of steps and an effective batch of 4 examples.')


def test_lost_key_terms_fail():
    assert not ok('So the values are as in the paper, a learning rate of 0.00005 that decays smoothly, warm-up for the first 3% of steps and an effective group of 4 at a time.')


def test_length_limits():
    assert not ok('The settings follow the paper, 0.00005, 3%, 4 examples, cosine schedule, batch.')


def test_overlap_and_burstiness():
    assert guards.overlap('a b c', 'a b c') == 1 and guards.overlap('a b', 'c d') == 0
    assert guards.burstiness('One two three. One two three.') == 0 and guards.burstiness('Short. This one is a good deal longer than that.') > 0


def test_split_long_keeps_whole_sentences():
    para = ' '.join(f'Sentence number {k} has exactly eight words in it.' for k in range(40))
    parts = guards.split_long(para)
    assert len(parts) >= 2 and all(p.endswith('.') and 25 <= len(p.split()) <= 170 for p in parts)


def test_blocks_keep_code_and_lists():
    answer = ('This is a paragraph of prose that is certainly long enough to be rewritten by the voice model.\n\n'
              '```python\nprint(1)\n\nprint(2)\n```\n\n- a list item\n- another\n\n## A heading\n\nShort line.')
    kinds = text.blocks(answer)
    assert [k for k, _ in kinds] == ['prose', 'keep', 'keep', 'keep', 'keep']
    assert text.join(kinds, ['REWRITTEN']).startswith('REWRITTEN\n\n```python')
    assert 'print(2)' in text.join(kinds, ['REWRITTEN'])
