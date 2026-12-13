"""Structured fields from NHTSA complaint texts with an open LLM (vLLM, GPU); output joins cases.pkl by row index.

Runs in a separate venv with vLLM (it pins its own torch):
    ~/vllm-env/bin/python scripts/llm_extract_nhtsa.py [--limit 200]
Input: data/raw/nhtsa/texts_v9.jsonl ({"idx", "text"}, the word "recall" already removed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "nhtsa"
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
COMPONENTS = ["engine", "transmission", "electrical", "battery_charging", "steering", "brakes", "airbags",
              "seat_belts", "fuel_system", "suspension", "body_structure", "doors_latches", "lights_visibility",
              "wheels_tires", "seats", "electronics_infotainment", "driver_assistance", "hvac", "exhaust", "other"]
MODES = ["stall_loss_of_power", "will_not_start", "sudden_acceleration", "brake_failure", "steering_failure",
         "fire_smoke", "fluid_leak", "noise_vibration", "warning_light_only", "airbag_non_deploy",
         "airbag_unexpected_deploy", "electrical_malfunction", "software_glitch", "breakage_crack",
         "corrosion_rust", "overheating", "other"]
BOOLS = ["while_driving", "at_highway_speed", "warning_light", "intermittent", "repeat_failure",
         "dealer_could_not_fix", "part_replaced", "known_issue", "other_owners_affected", "manufacturer_contacted"]
SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 120},
        "component": {"enum": COMPONENTS},
        "failure_mode": {"enum": MODES},
        "severity": {"type": "integer", "minimum": 0, "maximum": 3},
        **{b: {"type": "boolean"} for b in BOOLS},
        "repair_attempts": {"type": "integer", "minimum": 0, "maximum": 9},
    },
    "required": ["summary", "component", "failure_mode", "severity", *BOOLS, "repair_attempts"],
}
SYSTEM = f"""You extract structured fields from US vehicle owner complaints sent to NHTSA. Answer only with JSON.
summary: first, one short sentence naming the failing part and what it did.
component: the failing part, one of {COMPONENTS}.
failure_mode: what happened, one of {MODES}; use other if none fits.
severity: 0 annoyance/cosmetic, 1 malfunction without safety risk, 2 safety risk (loss of control, stall in traffic,
no brakes, fire risk), 3 crash, injury or fire actually happened.
while_driving / at_highway_speed: the failure happened while moving / at highway speed.
warning_light: a dashboard warning light or message is mentioned.
intermittent: the problem comes and goes.
repeat_failure: it happened more than once or came back after a repair.
dealer_could_not_fix: a dealer or mechanic could not find or fix it.
part_replaced: a part was replaced.
known_issue: the dealer, manufacturer, a bulletin or the owner says it is a known or common problem.
other_owners_affected: other owners or online reports with the same problem are mentioned.
manufacturer_contacted: the owner contacted the manufacturer.
repair_attempts: number of repair attempts mentioned (0 if none).
Use false / 0 when the text does not say."""


def sampling(SamplingParams):  # noqa: N803
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0, max_tokens=220, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0, max_tokens=220, guided_decoding=GuidedDecodingParams(json=SCHEMA))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(DIR / "texts_v9.jsonl")]
    rows = rows[: args.limit] if args.limit else rows
    out = DIR / ("llm_fields_sample.jsonl" if args.limit else "llm_fields.jsonl")
    done = {json.loads(line)["idx"] for line in open(out)} if out.exists() else set()
    rows = [r for r in rows if r["idx"] not in done]
    llm = LLM(MODEL, dtype="half", max_model_len=1536, gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    sp = sampling(SamplingParams)
    for s in range(0, len(rows), args.chunk):
        part = rows[s: s + args.chunk]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": r["text"][:1500] or "(empty)"}],
                                           tokenize=False, add_generation_prompt=True) for r in part]
        res = llm.generate(prompts, sp)
        with open(out, "a") as f:
            for r, o in zip(part, res, strict=True):
                try:
                    d = json.loads(o.outputs[0].text)
                except json.JSONDecodeError:
                    d = {}
                f.write(json.dumps({"idx": r["idx"], **d}) + "\n")
        print(f"{s + len(part)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
