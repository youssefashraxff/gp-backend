import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SKIP_MARKET = {"strategy_fit"}
SKIP_SITE = re.compile(r"\b(sun|sunrise|sunset|elevation|slope|terrain|height)\b", re.I)


def load_inputs():
    facts, asked = {}, []
    for prefix, name in (("M", "market_site01.json"), ("S", "site_output.json")):
        path = HERE / name
        if not path.exists():
            print(f"missing {name}, running without it")
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        out = data.get("output", data)
        links = {s["id"]: s["url"] for s in data.get("sources", [])}
        asked += [e["question"] for e in out.get("escalations", [])]
        for i, f in enumerate(out.get("facts", []), 1):
            if prefix == "M" and f.get("group") in SKIP_MARKET:
                continue
            if prefix == "S" and SKIP_SITE.search(f["claim"]):
                continue
            evidence = f.get("evidence") or {
                "source": next((links[s] for s in f.get("source_ids", []) if s in links), ""),
                "retrieved_at": "unknown",
            }
            if evidence["source"]:
                facts[f"{prefix}{i}"] = {"claim": f["claim"], **evidence}
    return facts, asked
