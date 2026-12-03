"""Model loading, generation, and hidden-state capture."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import resolve_model
from .grading import answer_from_ids

PROMPT = "Answer the following question with a short answer (a few words).\nQuestion: {q}"


def think_end_id(tok):
    """Token id of </think>, or None if this tokenizer has no such token (e.g. Qwen-Instruct)."""
    i = tok.convert_tokens_to_ids("</think>")
    return None if i is None or i == tok.unk_token_id else i


def load(model: str = "tiny", dtype: str = "auto", device: str = "auto", load_in_8bit: bool = False):
    """Load tokenizer + model. On a multi-GPU box (e.g. Kaggle 2xT4) layers are split automatically."""
    model_id = resolve_model(model)
    cuda = torch.cuda.is_available() and device != "cpu"
    if dtype == "auto":
        dtype = "float16" if cuda else "float32"
    kwargs = {"torch_dtype": getattr(torch, dtype)}
    if cuda:
        kwargs["device_map"] = "auto"
        if load_in_8bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    if not cuda:
        m.to("cpu")
    print(f"Loaded {model_id} | dtype={dtype} | device={'cuda' if cuda else 'cpu'}")
    return tok, m


def build_inputs(tok, prompt: str, think: bool):
    """Chat-format the prompt. For R1-style models with think=False, prefill an empty
    <think></think> block. Non-reasoning models (e.g. Qwen-Instruct) just get the chat template."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    if "think" in (tok.chat_template or ""):
        text = text.rstrip()
        if not text.endswith("<think>"):
            text += "<think>"
        text += "\n"
        if not think:
            text += "\n</think>\n\n"
    return tok(text, return_tensors="pt", add_special_tokens=False)


@torch.no_grad()
def generate_one(model, tok, question: str, think: bool = False, max_new_tokens: int = 256):
    """Greedy generation. Returns text, answer, per-token entropies, and the
    hidden state of the last prompt token at every layer, shape (L, d)."""
    inputs = build_inputs(tok, PROMPT.format(q=question), think).to(model.device)
    out = model(**inputs, output_hidden_states=True)
    # hidden_states[0] is the embedding output; [1:] are the transformer layers.
    # .cpu() before stacking because layers may live on different GPUs.
    hidden = torch.stack([h[0, -1].float().cpu() for h in out.hidden_states[1:]]).numpy()

    gen = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id,
    )
    new = gen.sequences[0, inputs["input_ids"].shape[1]:]
    ents = []
    for s in gen.scores:
        lp = torch.log_softmax(s[0].float(), -1)
        ents.append(float(-(lp.exp() * lp).sum()))
    text = tok.decode(new, skip_special_tokens=True)
    end_id = think_end_id(tok)
    ids = new.tolist()
    ends = [i for i, t in enumerate(ids) if end_id is not None and t == end_id]
    answer = answer_from_ids(ids, end_id, lambda x: tok.decode(x, skip_special_tokens=True), think)
    return {
        "text": text,
        "answer": answer,
        "entropies": ents,
        "think_end_idx": ends[0] if ends else None,
        # think mode, but the trace hit max_new_tokens before </think>: no answer to grade
        "truncated": bool(think and end_id is not None and not ends),
        "hidden": hidden,
    }


@torch.no_grad()
def sample_answers(model, tok, question: str, k: int = 10, temperature: float = 1.0,
                   think: bool = False, max_new_tokens: int = 64):
    inputs = build_inputs(tok, PROMPT.format(q=question), think).to(model.device)
    gen = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
        top_p=1.0, top_k=0, num_return_sequences=k, pad_token_id=tok.eos_token_id,
    )
    n = inputs["input_ids"].shape[1]
    end_id = think_end_id(tok)
    dec = lambda x: tok.decode(x, skip_special_tokens=True)
    # Truncated think-mode samples come back as "" -- callers should drop them, not cluster them.
    return [answer_from_ids(s[n:].tolist(), end_id, dec, think) for s in gen]


@torch.no_grad()
def generate_text(model, tok, prompt: str, think: bool = False, max_new_tokens: int = 16):
    inputs = build_inputs(tok, prompt, think).to(model.device)
    gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    end_id = think_end_id(tok)
    return answer_from_ids(gen[0, inputs["input_ids"].shape[1]:].tolist(), end_id,
                           lambda x: tok.decode(x, skip_special_tokens=True), think)
