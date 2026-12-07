"""Code checks on the model's answer. No model here."""


def value_ok(record, known):
    """A price counts only if it holds a number and appears, as written, in the cited fact."""
    value = str(record.get("value") or "")
    claim = known.get(record.get("id"), {}).get("claim", "")
    return any(c.isdigit() for c in value) and value in claim


def check(answer, known, site_name):
    facts, dropped = [], []
    for record in answer.get("prices", []):
        if record.get("kind") in ("sale", "rent") and value_ok(record, known):
            source = known[record["id"]]
            facts.append(
                {
                    "claim": (
                        f"{record['kind']} {record.get('property_type') or 'unknown type'}: "
                        f"{record['value']} {record.get('unit') or ''}".strip()
                    ),
                    "value": {**record, "source": source["source"]},
                    "type": "retrieved",
                    "evidence": {k: source[k] for k in ("source", "retrieved_at")},
                }
            )
        else:
            dropped.append(record)
    questions = list(answer.get("escalations", []))
    if not facts:
        questions.append(
            {
                "question": f"No sourced housing price or rent was found for {site_name}. "
                "Which range should be used?",
                "reason": "no source",
                "choices": ["I will give the prices", "A field check is needed"],
            }
        )
    return {
        "facts": facts,
        "escalations": questions,
        "summary": answer.get("summary", ""),
        "dropped": dropped,
    }
