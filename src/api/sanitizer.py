import json

ANSWER_KEYS = ("final_answer", "answer", "response")


def _strip_markdown_fences(text: str) -> str:
    """Removes wrapping ``` or ```json code fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def sanitize_agent_response(raw_text: object) -> str:
    """
    Deterministically unwraps single- or double-encoded JSON strings returned by
    openai/gpt-oss-20b, falling back cleanly to readable plain text.
    """
    if raw_text is None:
        return ""

    current: object = str(raw_text).strip()

    for _ in range(2):
        if isinstance(current, dict):
            extracted = None
            for key in ANSWER_KEYS:
                if key in current:
                    extracted = current[key]
                    break
            if extracted is None:
                return json.dumps(current, ensure_ascii=False)
            current = extracted
            continue

        if not isinstance(current, str):
            return str(current).strip()

        cleaned = _strip_markdown_fences(current)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return cleaned

        if isinstance(parsed, (dict, str)):
            current = parsed
        else:
            return cleaned

    if isinstance(current, dict):
        for key in ANSWER_KEYS:
            if key in current:
                return str(current[key]).strip()
        return json.dumps(current, ensure_ascii=False)

    return _strip_markdown_fences(str(current))


if __name__ == "__main__":
    cases = [
        ("Plain text", "Price is 118,000 LKR."),
        ("Single JSON", '{"final_answer": "Price is 118,000 LKR."}'),
        ("Double JSON", '"{\\"answer\\": \\"Price is 118,000 LKR.\\"}"'),
        ("Fenced JSON", '```json\n{"response": "Approved"}\n```'),
        ("Malformed JSON", '{"broken": '),
    ]
    for label, sample in cases:
        print(f"{label:15} -> {sanitize_agent_response(sample)}")