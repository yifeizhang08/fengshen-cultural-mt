"""Shared helper: batched greedy generation with a LOCAL Hugging Face model.

Used by 05_run_models.py and 06_judge.py. Nothing leaves the machine.
Works for text-only chat models and for the newer multimodal checkpoints
(Gemma 4, Qwen3.6), which are loaded with AutoModelForImageTextToText when
AutoModelForCausalLM refuses them; we only ever pass text.
"""
import re


def strip_thinking(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel\|?>thought.*?<channel\|>", "", text, flags=re.S)  # Gemma-style
    return text.strip()


class HFGenerator:
    def __init__(self, model_id, max_new_tokens=300, trust_remote_code=False):
        import torch
        import transformers as tf
        self.torch = torch
        self.tok = tf.AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.tok.padding_side = "left"                 # needed for batched generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(dtype=torch.bfloat16, device_map="auto", trust_remote_code=trust_remote_code)
        try:
            self.model = tf.AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except (ValueError, KeyError):
            self.model = tf.AutoModelForImageTextToText.from_pretrained(model_id, **kw)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def _chat_text(self, system, prompt):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for m in (msgs, [{"role": "user", "content": system + "\n\n" + prompt}]):
            for extra in ({"enable_thinking": False}, {}):     # Qwen: switch thinking off
                try:
                    return self.tok.apply_chat_template(m, tokenize=False,
                                                        add_generation_prompt=True, **extra)
                except Exception:
                    continue
        raise RuntimeError("chat template failed")

    def generate(self, pairs, batch_size=8):
        """pairs: list of (system, prompt). Returns list of answers in the same order."""
        out = []
        for i in range(0, len(pairs), batch_size):
            texts = [self._chat_text(s, p) for s, p in pairs[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                          do_sample=False, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out += [strip_thinking(t) for t in self.tok.batch_decode(new, skip_special_tokens=True)]
        return out
