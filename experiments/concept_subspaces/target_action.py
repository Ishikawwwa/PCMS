"""A constrained choice between selecting an observed entity and an ordinary operation."""


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def action_schema(entity_ids, operations, *, revisit=False):
    ordinary = _object({"name": {"type": "string", "enum": list(operations)},
                        "argument": {"type": "string", "maxLength": 320}})
    choices = [ordinary]
    if entity_ids:
        optional_text = {"type": ["string", "null"], "maxLength": 320}
        properties = {"name": {"type": "string", "enum": ["select_target"]},
                                "target": {"type": "string", "enum": sorted(entity_ids)},
                                "missing": optional_text, "move": optional_text}
        if revisit:
            choices.append(_object(dict(properties, purpose={"type":"string","enum":["inspect"]},
                                        missing={"type":"string","minLength":1,"maxLength":160})))
            choices.append(_object(dict(properties, purpose={"type":"string","enum":["commit"]},
                                        missing={"type":"null"})))
        else:
            choices.append(_object(properties))
    return _object({"action": {"anyOf": choices}})


def decode_action(payload, entity_ids, operations, *, revisit=False):
    """Validate again before any adapter may execute the provider's response."""
    if not isinstance(payload, dict) or set(payload) != {"action"}:
        raise ValueError("Expected one action")
    action = payload["action"]
    if not isinstance(action, dict):
        raise ValueError("Expected an action object")
    name = action.get("name")
    if name == "select_target":
        fields = {"name", "target", "missing", "move"}
        if revisit:
            fields.add("purpose")
        if set(action) != fields or action["target"] not in entity_ids:
            raise ValueError("Selection requires an observed target")
        for field in ("missing", "move"):
            value = action[field]
            if value is not None and (not isinstance(value, str) or len(value) > 320):
                raise ValueError("Invalid selection detail")
        if revisit:
            purpose, field = action["purpose"], action["missing"]
            if purpose == "inspect" and (not field or not field.strip() or len(field)>160 or field.strip().casefold() in {"?", "none", "unknown"}):
                raise ValueError("An inspection requires a named missing fact")
            if purpose not in ("inspect", "commit") or (purpose == "commit" and field is not None):
                raise ValueError("Choose an inspection or a commitment")
        return name, {key: action[key] for key in fields if key != "name"}
    if name not in operations or set(action) != {"name", "argument"}:
        raise ValueError("Unknown operation")
    arg = action["argument"]
    if not isinstance(arg, str) or not arg.strip() or len(arg) > 320:
        raise ValueError("Invalid operation argument")
    return name, arg.strip()
