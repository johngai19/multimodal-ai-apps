"""Qwen3-VL loader shared by ch02/ch03/ch10/ch13/ch15/ch16.

Model id and quantization are configurable through environment variables so the
same code runs against the tier that fits the local GPU:
  VLM_MODEL   default Qwen/Qwen3-VL-4B-Instruct
  VLM_QUANT   4bit | none   (default 4bit on <=12GB GPUs)
"""
import os, time, torch
from PIL import Image

MODEL_ID = os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
_model = None
_processor = None

def load_vlm(quant=None):
    global _model, _processor
    if _model is not None:
        return _model, _processor
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as ModelCls
    except ImportError:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    quant = quant if quant is not None else os.environ.get("VLM_QUANT", "4bit")
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto"}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4")
    t0 = time.time()
    _processor = AutoProcessor.from_pretrained(MODEL_ID)
    _model = ModelCls.from_pretrained(MODEL_ID, **kwargs)
    _model.eval()
    print(f"[vlm] loaded {MODEL_ID} quant={quant} in {time.time()-t0:.1f}s, "
          f"gpu_mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    return _model, _processor

def ask(image_path, prompt, max_new_tokens=256):
    model, processor = load_vlm()
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = out[0][inputs["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()
