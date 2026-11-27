"""The voice model: a base model plus a LoRA adapter. It runs on this machine (Apple GPU, CUDA GPU, or slowly on CPU)."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = 'Qwen/Qwen3-14B-Base'
START_ADAPTER = 'YixuanEvenXu/Qwen3-14B-Base-HIP-adapter'       # Xu et al., "Base Models Look Human To AI Detectors"
DEFAULT_ADAPTER = 'cloudmark/cloudmark-voice-qwen3-14b'


def device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_base(base=BASE, dtype=torch.float16):
    """The base model. Newer versions of transformers call the argument `dtype`, older ones `torch_dtype`."""
    try:
        return AutoModelForCausalLM.from_pretrained(base, dtype=dtype, use_safetensors=True)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, use_safetensors=True)


def prompt(text):
    """The format the adapter was trained on: the text to rewrite between source tags, then an open target tag."""
    return '<source_text>\n' + text.strip() + '\n</source_text>\n\n<target_text>\n'


class Voice:
    def __init__(self, adapter=DEFAULT_ADAPTER, base=BASE, half=True):
        self.device = device()
        self.tok = AutoTokenizer.from_pretrained(START_ADAPTER, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = 'left'
        dtype = torch.float16 if half and self.device != 'cpu' else torch.float32
        self.model = PeftModel.from_pretrained(load_base(base, dtype), adapter).to(self.device).eval()

    def candidates(self, texts, n=5, temperature=1.0, top_p=0.95):
        """For each text, `n` sampled rewrites. Texts of similar length should be passed together, to waste little padding."""
        enc = self.tok([prompt(t) for t in texts], return_tensors='pt', padding=True, truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=int(enc['input_ids'].shape[1] * 1.5) + 40, do_sample=True,
                                      temperature=temperature, top_p=top_p, num_return_sequences=n,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        start = enc['input_ids'].shape[1]
        decoded = [self.tok.decode(x[start:], skip_special_tokens=True).split('</target_text>', 1)[0].strip() for x in out]
        return [decoded[k * n:(k + 1) * n] for k in range(len(texts))]

    def surprise(self, texts):
        """Mean loss per token of each text under the base model with the adapter switched off. Machine text is the text a
        language model finds most predictable, so a higher number means less machine-like. This is a zero-shot detector."""
        self.tok.padding_side = 'right'
        enc = self.tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(self.device)
        self.tok.padding_side = 'left'
        with torch.no_grad(), self.model.disable_adapter():
            logits = self.model(**enc).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), enc['input_ids'][:, 1:], reduction='none')
        mask = enc['attention_mask'][:, 1:].float()
        return ((loss * mask).sum(1) / mask.sum(1)).tolist()
