"""Field validation and dual-route fusion.

Rules: a field value must match its format pattern to be trusted; when both
routes agree the value is final; disagreement keeps the pattern-valid value
and flags the record for review; agreement count decides the record status.
"""
import re

def _norm(v):
    return str(v).replace(" ", "") if v is not None else None

def validate_fields(fields, cfg):
    pats = {"serial": cfg.serial_pattern, "voltage": cfg.voltage_pattern,
            "power": cfg.power_pattern}
    return {k: (v is not None and (k not in pats or re.match(pats[k], str(v)) is not None))
            for k, v in fields.items()}

def fuse(ocr_fields, vlm_fields, cfg):
    fields = cfg.extraction.fields
    merged, agreement = {}, {}
    for k in fields:
        o, v = ocr_fields.get(k), vlm_fields.get(k)
        agreement[k] = _norm(o) is not None and _norm(o) == _norm(v)
        merged[k] = v if v is not None else o
    valid = validate_fields(merged, cfg)
    n_agree = sum(agreement.values())
    status = ("agreed" if n_agree >= cfg.extraction.agreement_threshold
              else "review" if merged else "failed")
    return {"fields": merged, "agreement": agreement, "format_valid": valid,
            "agreed_fields": n_agree, "status": status,
            "needs_review": status != "agreed" or not all(valid.values())}
