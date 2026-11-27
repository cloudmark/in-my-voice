# in-my-voice

Train a small model on your own writing, then have it rewrite a chat model's answers so they sound like you, with the facts checked against the original.

This is the code behind three posts, which explain why each step exists and what it scored:

1. [I Didn't Write This Post](https://cloudmark.github.io/I-Did-Not-Write-This-Post/): the idea, and the easy way (your posts in a chat model's prompt)
2. [80,000 Words of Me](https://cloudmark.github.io/80000-Words-Of-Me/): training a model on your own writing
3. [The Detector Was Not Impressed](https://cloudmark.github.io/The-Detector-Was-Not-Impressed/): the detector and the pipeline

## What it does

```
your question ──► chat model (your choice, via OpenRouter) ──► plain answer
                                                                   │
                     ┌─────────────────────────────────────────────┘
                     ▼
   1. key terms      chat model    the words a rewrite must not lose
   2. rewrite        voice model   ten rounds, five candidates each, every candidate checked by the guards
   3. judge          chat model    every paragraph read against the plain answer
   4. roll back      no model      a wrong paragraph goes back to its newest round that was not wrong
   5. patch          chat model    last resort: a few words changed
                     │
                     ▼
              the answer, in your voice
```

The **voice model** writes every word of the final prose. It is `Qwen/Qwen3-14B-Base` with a LoRA adapter, and it runs on your own machine. The **chat model** only lists terms and checks facts.

## What you need

- Python 3.10 or newer.
- An Apple Silicon Mac with about 48 GB of memory or more, or a CUDA GPU with about 32 GB. The base model is 28 GB in 16-bit floats. It will not run on a small laptop.
- An [OpenRouter](https://openrouter.ai) key for the chat model.

```bash
git clone https://github.com/cloudmark/in-my-voice
cd in-my-voice
pip install -e .
cp .env.example .env      # then put your OpenRouter key in .env
```

## Chat

```bash
in-my-voice chat
```

It lists the newest models on OpenRouter and asks which one to use. Type a number, or part of a name to search. Then ask something. The plain answer is printed first, and the rewrite follows once the rounds are done.

```
Which model should write the plain answer?
   1. ...
Number, or part of a name to search: qwen

you> Why does a hash map need a load factor?
--- plain answer ---
...
  round 1 of 10: 3 of 3 paragraphs changed
  ...
--- in my voice (212s; 1 of 3 paragraphs rolled back or patched; /report for details) ---
...
```

Useful options:

| Option | What it does |
|---|---|
| `--model ID` | Skip the question and use this OpenRouter model |
| `--adapter PATH_OR_ID` | Use your own trained adapter. The default is [`cloudmark/cloudmark-voice-qwen3-14b`](https://huggingface.co/cloudmark/cloudmark-voice-qwen3-14b), which writes like the author of the posts, not like you |
| `--rounds N` | Fewer rounds are faster and stay closer to the plain answer. Ten is what the posts measured |
| `--no-plain` | Do not print the plain answer first |
| `--save FILE` | Append every exchange, with all rounds and the report, as JSON lines |

Every answer is followed straight away by a short table of statistics: what the check did to each paragraph, how many words the rewrite still shares with the plain answer, how surprising each version is to the base model (higher reads less machine-like), and how the two compare on a few habits such as *we*, *I*, contractions and sentence length.

A second table shows the text after every round, from round 0 (the plain answer) to the last, and then after the check: how many words it still shares with the plain answer and how surprising it is to the base model, with a bar so the trend is visible. That surprise figure is a local stand-in for a detector. It is the signal the pipeline itself uses to choose candidates, it costs nothing and needs no service, but it is not the score a commercial detector would give.

Inside the chat, `/plain` shows the plain answer again, `/report` shows what happened to each paragraph, `/stats` shows the table again, and `/quit` leaves.

Only prose paragraphs are rewritten. Code blocks, lists, tables and headings in the answer are passed through untouched.

It is not fast. Ten rounds take about a minute per paragraph on a Mac Studio.

## Train it on your own writing

**1. Collect your writing.** Put plain-text or Markdown files that you wrote yourself in a folder. Prefer things written before chat models existed, so every word is known to be yours. About 80,000 words gave the model in the posts; 20,000 already moves the voice a long way.

**2. Build pairs.** A chat model writes a bland version of each of your paragraphs. The bland version is the input and your paragraph is the target.

```bash
in-my-voice pairs my-writing/ data/
```

This writes `data/train.json` and `data/held.json`. One pair in ten is held back for testing. Your text is sent to the chat model you pick, so choose one you are happy to send it to.

**3. Train.**

```bash
in-my-voice train data/ adapters/
```

It continues the training of the adapter published by Xu et al., saves one adapter per pass, and prints the loss on the held-back pairs after each. Use the pass with the lowest held-back loss. In every run so far that was the first pass: after it, the model starts to memorise.

**4. Use it.**

```bash
in-my-voice chat --adapter adapters/pass-1
```

To compare what it writes with what you write, `in-my-voice measure mine.txt model.txt` counts habits in each: how often you say *we*, *you* and *I*, contractions, sentence lengths and so on.

## Rewrite a list of paragraphs

```bash
in-my-voice rewrite paragraphs.json out.json --model qwen/qwen4-max
```

`paragraphs.json` is a JSON list of strings. `out.json` holds the original, the key terms, every round, the final text and a report per paragraph.

## What it does not do

- **It does not guarantee the facts.** The guards catch damage that leaves a mark: a changed number, a hole where a word dropped out, a lost key term. The judge is a model and misses things. Read the result against the original.
- **It does not guarantee anything about detectors.** In the posts, five runs over twelve paragraphs scored 66% to 97% human on one commercial detector after the full pipeline, and 0% to 96% without the final check. That is one detector and one short text.
- **The default adapter is one person's voice.** Train your own.

## Intended use

Research and study of style transfer and of AI-text detection, and writing in your own voice. Following the request of the authors of the starting adapter: do not use this to evade academic-integrity, authorship or provenance systems, and do not use it to present machine text as written by someone who did not write it.

## Where the ideas come from

- [Xu et al., *Base Models Look Human To AI Detectors*](https://arxiv.org/abs/2605.19516), 2026: a base model with an adapter, run again and again on its own output. The starting adapter is theirs.
- [Cheng et al., *Adversarial Paraphrasing*](https://arxiv.org/abs/2506.07001), 2025: let a detector choose the next word at every step of the writing. Here the base model's own surprise chooses among whole candidates.
- [Wang et al., *DEPO*](https://arxiv.org/abs/2606.00392), 2026: the rewriter is trained to keep its rewrites, on average, above a fixed similarity to the original. Here a judge reads each rewrite against the original afterwards, and nothing is trained.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover the guards and the splitting of answers. They need no model and no key.

## Licence

Apache-2.0.
