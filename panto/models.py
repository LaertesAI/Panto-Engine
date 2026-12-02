"""Loading of tokenizer, student, teacher and adapters."""
import os

import torch


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def cuda_dtype(dev=None):
    """bfloat16 on Ampere+ GPUs (sm_80+: L4/A100/RTX 30+), float16 on Turing/Volta (Colab T4), float32 on CPU."""
    dev = dev or device()
    if dev != "cuda":
        return torch.float32
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return torch.bfloat16
    return torch.float16


def load_tok(model_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def end_ids(tok):
    ids = []
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.append(i)
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


def end_text(tok):
    return "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token


def is_model_dir(path):
    """True for a plain model folder (config.json, no adapter_config.json)."""
    return os.path.isfile(os.path.join(path, "config.json")) and not os.path.isfile(os.path.join(path, "adapter_config.json"))


def scale_lora(m, scale):
    """PANTO_LORA_SCALE: the LoRA update times scale, before merging. 0 is the base model, 1 the trained adapter."""
    if scale == 1.0:
        return
    for mod in m.modules():
        if isinstance(getattr(mod, "scaling", None), dict):
            for k in mod.scaling:
                mod.scaling[k] *= scale


def load_student(model_id, adapter=None, dev=None, merge=True):
    """The student in bf16/fp16 on the GPU (float32 on the CPU), with an adapter merged into the weights."""
    from transformers import AutoModelForCausalLM
    dev = dev or device()
    dtype = cuda_dtype(dev)
    if adapter and is_model_dir(adapter):                 # a merged model folder (panto edit): no adapter to apply
        model_id, adapter = adapter, None
    if os.environ.get("PANTO_STUDENT_4BIT") == "1" and dev == "cuda" and not adapter:
        # Reference runs only: a larger base model in 4 bit NF4, measured on the same test sets without an adapter.
        return load_teacher(model_id, four_bit=True)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    if adapter:
        from peft import PeftModel
        from .liveedit import apply_base_edits
        apply_base_edits(m, adapter)                      # base weights changed by live edits during training
        m = PeftModel.from_pretrained(m, adapter)
        scale_lora(m, float(os.environ.get("PANTO_LORA_SCALE", "1")))
        if merge:
            m = m.merge_and_unload()
        m.eval()
    return m


def load_teacher(model_id, four_bit=True):
    from transformers import AutoModelForCausalLM
    dt = cuda_dtype("cuda")
    if not four_bit:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, attn_implementation="sdpa").cuda().eval()
    from transformers import BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt)
    return AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map={"": 0},
                                                dtype=dt, attn_implementation="sdpa").eval()


def export_merged(model_id, adapter, out_dir):
    """Writes the student with the merged adapter as a plain model folder (safetensors plus tokenizer).
    The router loads this folder without peft."""
    m = load_student(model_id, adapter, dev="cpu")
    m.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)      # 1 GB instead of 2
    load_tok(model_id).save_pretrained(out_dir)
    return out_dir


def inner_and_head(model):
    """The transformer body and the output layer of a causal LM, with or without a peft wrapper."""
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    return base.model, base.lm_head


def adapter_dir(spec, run_id):
    return os.path.join(spec.path("cache"), run_id, "adapter")
