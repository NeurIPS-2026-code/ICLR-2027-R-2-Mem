import json

from .common import (
    MODULES,
    ROOT,
    TEMPERATURE,
    condition,
    prompt,
    read,
    schema,
    seed_for,
)

DIMENSIONS = {
    "Planning": {
        "Info Needs Coverage",
        "Info Needs Non-Redundancy",
        "Tool–Info Alignment",
        "Planning Efficiency",
    },
    "Reflection": {
        "Sufficiency Judgment Accuracy",
        "Minimal Sufficiency Recognition",
        "Follow-up Query Quality",
        "Answer Completeness Awareness",
    },
}
ROLES = read(ROOT / "prompts" / "learner_roles.json")
FIELDS = schema("thinking", "summary", "situation", "experience")


def evaluation_messages(question, references, prediction, trace):
    history = "".join(
        f"(step {i})\n[Planning]\nplan: {t['plan']}\n[Reflection]\n"
        f"'temp_memory': {t['temp_memory']}\n'decision': {t['decision']}\n\n"
        for i, t in enumerate(trace)
    )
    history += "[Answering]\nintegrated_memory:" + trace[-1]["temp_memory"]["content"]
    text = prompt("evaluator_user")
    for key, value in [
        ("QUESTION", question),
        ("REFERENCE_ANSWER", " | ".join(map(str, references))),
        ("MODEL_ANSWER", prediction),
        ("TRACE", history),
    ]:
        text = text.replace("{" + key + "}", value)
    return [
        {"role": "system", "content": prompt("evaluator_system")},
        {"role": "user", "content": text},
    ]


def validate(rows, n):
    index = {}
    for row in rows:
        i, name = row["step"], row["module"]
        scores = {
            k.replace("--", "–").replace("Tool-Info", "Tool–Info"): v
            for k, v in row["rubrics"].items()
        }
        if type(i) is not int or not 0 <= i < n or (i, name) in index:
            raise ValueError("Invalid or duplicate step")
        if set(scores) != DIMENSIONS[name] or any(
            type(v) is not int or not 0 <= v <= 3 for v in scores.values()
        ):
            raise ValueError("Invalid rubric")
        if not row["reason and advice"].strip():
            raise ValueError("Missing diagnosis")
        index[i, name] = dict(row, rubrics=scores)
    if len(index) != 2 * n:
        raise ValueError("Missing module")
    return [index[i, m] for i in range(n) for m in MODULES]


def evaluate(judge, messages, n):
    for _ in range(8):
        out = judge(
            messages,
            temperature=TEMPERATURE,
            max_completion_tokens=4096,
            response_format={"type": "json_object"},
        )
        choice = out.choices[0]
        if choice.finish_reason == "stop":
            try:
                scores = validate(json.loads(choice.message.content)["results"], n)
                return {"results": scores, "model": out.model}
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
    raise RuntimeError("No valid complete evaluation after eight attempts")


def example(question, trace, grade):
    i, module = grade["step"], grade["module"]
    step = trace[i]
    if module == "Planning":
        if i:
            question = trace[i - 1]["decision"].get("new_request") or question
        info = f'"question": {question}\n"plan": {step["plan"]}'
        key = condition(question)
    else:
        notes = step["temp_memory"]["content"]
        info = f'"temp_memory": {notes}\n"decision": {step["decision"]}'
        key = condition(question, notes)
    return key, {"question": question, "info": info, "reason": grade["reason and advice"]}


def distill(model, template, inputs, seed, rewrite):
    rule = prompt("rule") + "\n\n" if rewrite else ""
    name = template.rsplit("_", 1)[0]
    messages = [
        {
            "role": role,
            "content": prompt(f"{name}_{role}").format(rule=rule, **inputs, **ROLES[template]),
        }
        for role in ("system", "user")
    ]
    for attempt in range(6):
        out = model(
            messages,
            temperature=TEMPERATURE,
            max_tokens=1024,
            seed=seed + attempt,
            extra_body={"structured_outputs": {"json": FIELDS}},
        )
        choice = out.choices[0]
        try:
            data = json.loads(choice.message.content)
        except (ValueError, TypeError):
            continue
        if (
            choice.finish_reason == "stop"
            and isinstance(data, dict)
            and set(data) == set(FIELDS["required"])
            and all(isinstance(s, str) and s.strip() for s in data.values())
        ):
            return data
    raise RuntimeError(f"Invalid learner output for {template}")


def learn(model, seed, qid, question, trace, grades):
    items = []
    for grade in validate(grades, len(trace)):
        total = sum(grade["rubrics"].values())
        if 5 < total < 10:
            continue
        i, module = grade["step"], grade["module"]
        key, inputs = example(question, trace, grade)
        quality = "positive" if total >= 10 else "corrective"
        template = f"learn_{module.lower()}_{quality}"
        call_seed = seed_for(seed, f"{qid}-{i}-{module}")
        context = distill(model, template, inputs, call_seed, False)
        rule = distill(model, template, inputs, call_seed, True)
        items.append(
            {
                "qid": qid,
                "step": i,
                "module": module,
                "score": total,
                "condition": key,
                "summary": context["summary"],
                "situation": context["situation"],
                "experience": rule["experience"],
            }
        )
    return items
