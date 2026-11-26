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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 4096:
        parser.error("--rounds must be between 1 and 4096")
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        for index in range(args.rounds):
            target.write("\n".join(records(index)))
            target.write("\n")


if __name__ == "__main__":
    main()
