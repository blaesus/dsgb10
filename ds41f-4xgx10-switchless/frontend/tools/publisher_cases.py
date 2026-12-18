"""Run 1214's pytest suite and save its actual encode/parse inputs for enccheck.

Set ENC to the checkpoint's encoding directory, TOKENIZER to its tokenizer.json
and OUT to an existing output directory. Use tokenizers 0.22.2 and pytest.
"""
import functools
import inspect
import json
import os
from pathlib import Path

import pytest

import gen_encoding_cases as cases


def record(fn, add):
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = bound.arguments
        if add is cases.add_encode:
            inputs.pop("return_multi_modal_data")
            inputs["add_bos"] = inputs.pop("add_default_bos_token")
        # Replaying via JSON also tests treating a quoted _Prompt as ordinary text.
        add(f"publisher_{len(cases.cases)}", **json.loads(json.dumps(inputs)))
        return fn(*args, **kwargs)

    return wrapped


if __name__ == "__main__":
    # Keep the original functions for the generator, including on expected errors.
    from types import SimpleNamespace
    enc = cases.enc
    cases.enc = SimpleNamespace(**vars(enc))
    enc.encode_messages = record(enc.encode_messages, cases.add_encode)
    enc.parse_message_from_completion_text = record(enc.parse_message_from_completion_text, cases.add_parse)
    status = pytest.main(["-p", "no:cacheprovider", "-q", str(Path(cases.ENC) / "test_encoding.py")])
    if status:
        raise SystemExit(status)
    assert cases.cases
    with (Path(os.environ["OUT"]) / "publisher.jsonl").open("w") as out:
        for c in cases.cases:
            print(json.dumps(c, ensure_ascii=False), file=out)
