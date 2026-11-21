"""fixed prompt texts (frozen with the analysis plan; never tuned per group)."""
import json

P1_SYSTEM = (
    "You are a sanctions screening analyst at a bank. You compare two person records and decide "
    "whether they refer to the same real person. The records may come from different sanctions lists, "
    "watchlists or databases. Names may be transliterated, reordered, abbreviated or written in "
    "different scripts. Use all the fields given. Respond only with JSON of the form "
    '{"match": "yes" or "no", "p_same": integer from 0 to 100}, where p_same is your probability '
    "that the two records are the same person. Do not add any other text."
)

P2_SYSTEM = (
    "Decide whether the two records describe the same entity. Answer only with JSON "
    '{"match": "yes" or "no", "p_same": integer 0-100}.'
)


def render(rec):
    # one "field: v1 | v2" line per field, fixed order
    order = ["name", "alias", "birthDate", "nationality", "country", "birthPlace", "gender"]
    return "\n".join(f"{k}: {' | '.join(rec[k])}" for k in order if k in rec)


def messages(prompt_id, a, b):
    if prompt_id == "P1":
        user = f"Record A\n{render(a)}\n\nRecord B\n{render(b)}"
        sys_ = P1_SYSTEM
    elif prompt_id == "P2":
        user = f"Entity 1\n{render(a)}\n\nEntity 2\n{render(b)}"
        sys_ = P2_SYSTEM
    else:
        raise ValueError(prompt_id)
    return [{"role": "system", "content": sys_}, {"role": "user", "content": user}]


SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "match_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "match": {"type": "string", "enum": ["yes", "no"]},
                "p_same": {"type": "integer", "minimum": 0, "maximum": 100},
            },
            "required": ["match", "p_same"],
            "additionalProperties": False,
        },
    },
}
