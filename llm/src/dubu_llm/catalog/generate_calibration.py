#!/usr/bin/env python3
"""Write a deterministic starter imatrix corpus generated from original examples."""
import argparse
import json
from pathlib import Path

SITES = ("ridge", "forest", "valley", "harbor", "garden", "plain")
UNITS = ("temperature", "rainfall", "pressure", "humidity", "wind", "light")


def records(index):
    a, b = (index * 13 + 19) % 181 + 7, (index * 17 + 23) % 67 + 2
    site = SITES[index % len(SITES)]
    unit = UNITS[(index // len(SITES)) % len(UNITS)]
    yield f"""Python reference function for observation group {index}
from collections import defaultdict
def aggregate_{site}(observations):
    totals = defaultdict(int)
    for sensor, values in observations:
        totals[sensor] += sum(values)
    return sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))
assert aggregate_{site}([("first", [{a}, {b}]), ("second", [{a}])])[0][0] == "first"
"""
    yield f"""Math exercise {index}. A depot starts with {a} crates and receives {b}
crates each morning for three days. One quarter of the final shipment is set
aside, rounded down. The inventory after receiving is {a} + 3 × {b} =
{a + 3 * b}. The reserve is {(a + 3 * b) // 4} and distribution can use
{a + 3 * b - (a + 3 * b) // 4}. Their sum recovers the total shipment.
"""
    tool = {"name": f"read_{unit}", "description": f"Read verified {unit} observations",
            "parameters": {"type": "object", "properties": {"site": {"type": "string"},
                            "samples": {"type": "integer", "minimum": 1}}, "required": ["site", "samples"]}}
    tool_call = {"type": "function", "function": {"name": tool["name"],
                 "arguments": {"site": site, "samples": b}}}
    yield "Tool schema\n" + json.dumps(tool, ensure_ascii=False) + "\nTool call\n" + json.dumps(tool_call) + "\n"
    yield f"""Field journal {index}. The {site} station stores {a} sample jars.
At dawn we moved {b} empty trays away from the station and read the
{unit} instrument twice. A passing cloud cooled the shelter. Because
the observation intervals varied, the next reading was scheduled using
the clock in the laboratory. The handwritten log stayed with the sample jars.
"""
    yield f"""다국어 기록 {index}. 관측소에서 표본 {a}개를 확인한 뒤 기록을 남겼다.
바람이 강해져 일정표를 바꾸었지만 측정 방법은 그대로 유지했다.
観測日誌 {index}。倉庫に試料が {a} 個あり、新しい記録が {b} 件届いた。
担当者は測定時刻を確認して、次の観測を予定表に記入した。
Diario de campo {index}. Hay {a} muestras y {b} entradas nuevas.
El equipo revisó la hora de medición antes de programar la siguiente visita.
"""


QUESTIONS = (
    "Summarize the {site} station log in two sentences.",
    "Write a Python function that returns the median {unit} reading.",
    "How many crates remain after {b} are shipped from {a}?",
    "Call the {unit} tool for the {site} site with {b} samples.",
    "{site} 관측소의 {unit} 기록을 한국어로 요약해 주세요.",
)


def conversation(index):
    """One multi-turn chat in role-tagged form, built from the same original examples."""
    a, b = (index * 13 + 19) % 181 + 7, (index * 17 + 23) % 67 + 2
    site = SITES[index % len(SITES)]
    unit = UNITS[(index // len(SITES)) % len(UNITS)]
    body = list(records(index))
    turns = [("system", "You are a careful field-station assistant. Think step by step before answering.")]
    for turn in range(3):
        slot = (index + turn) % len(QUESTIONS)
        question = QUESTIONS[slot].format(site=site, unit=unit, a=a, b=b)
        answer = body[slot % len(body)].strip()
        if slot == 2:
            answer = f"Reasoning: {a} - {b} = {a - b}.\nAnswer: {a - b} crates remain."
        turns += [("user", question), ("assistant", answer)]
    return turns


def render(turns, template=None):
    if template is None:
        return "".join(f"<|{role}|>\n{text}\n" for role, text in turns) + "<|end|>\n"
    return template.render(messages=[{"role": role, "content": text} for role, text in turns],
                           add_generation_prompt=False, bos_token="", eos_token="")


def variant_records(variant, index, template=None):
    """Calibration and held-out evaluation text for one round of a corpus variant."""
    if variant == "synthetic-v1":
        return "\n".join(records(index)) + "\n"
    if variant == "chat-v1":
        return render(conversation(index), template)
    if variant == "mixed-v1":
        return variant_records("synthetic-v1" if index % 2 else "chat-v1", index, template)
    raise ValueError(f"unknown corpus variant {variant}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=256)
    parser.add_argument("--variant", choices=("synthetic-v1", "chat-v1", "mixed-v1"), default="synthetic-v1")
    parser.add_argument("--offset", type=int, default=0,
                        help="first round index; use a disjoint range for held-out evaluation text")
    parser.add_argument("--chat-template", type=Path,
                        help="render chat rounds with the model's Jinja chat template (requires jinja2)")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 4096 or not 0 <= args.offset <= 10_000_000:
        parser.error("--rounds must be between 1 and 4096 and --offset between 0 and 10000000")
    template = None
    if args.chat_template is not None:
        import jinja2

        environment = jinja2.Environment(undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        template = environment.from_string(args.chat_template.read_text(encoding="utf-8"))
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        for index in range(args.offset, args.offset + args.rounds):
            target.write(variant_records(args.variant, index, template))


if __name__ == "__main__":
    main()
