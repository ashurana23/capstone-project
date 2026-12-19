import json

CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": "string or null"},
    "product": {"type": "string or null"},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},      
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number or null"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)         
    return "\n".join(lines)


def parse(raw):
    
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"not JSON: {error}")
    if not isinstance(result, dict):
        raise ValueError("not a JSON object")
    return result


def type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "string or null":
        return value is None or isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number or null":
        
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
    return False


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        if not type_ok(result[key], rule["type"]):
            problems.append(f"{key} has the wrong type")
        elif "allowed" in rule and result[key] not in rule["allowed"]:
            problems.append(f"{key} must be one of {rule['allowed']}")
    return problems