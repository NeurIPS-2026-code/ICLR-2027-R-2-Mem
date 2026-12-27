import json
import math
import warnings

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


def evaluate(judge, messages, n, temperature=TEMPERATURE):
    for _ in range(8):
        out = judge(
            messages,
            temperature=temperature,
            max_completion_tokens=4096,
            response_format={"type": "json_object"},
        )
        choice = out.choices[0]
        if choice.finish_reason == "stop":
            try:
                scores = json.loads(choice.message.content)["results"]
            except (TypeError, ValueError, KeyError):
                continue
            if isinstance(scores, list):
                if len(scores) < n * len(MODULES):
                    warnings.warn(f"Using {len(scores)} returned grades for {n} steps")
                return {"results": scores, "model": out.model}
    raise RuntimeError("No readable evaluation after eight attempts")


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
    return key, {"question": question, "info": info, "reason": grade.get("reason and advice") or ""}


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
    seen = set()
    for grade in grades:
        if not isinstance(grade, dict):
            warnings.warn(f"{qid} skipped unreadable grade")
            continue
        i, module, scores = grade.get("step"), grade.get("module"), grade.get("rubrics")
        if (
            type(i) is not int
            or not 0 <= i < len(trace)
            or module not in MODULES
            or (i, module) in seen
            or not isinstance(scores, dict)
            or not scores
            or not all(type(x) in (int, float) and math.isfinite(x) for x in scores.values())
        ):
            warnings.warn(f"{qid} skipped unusable or duplicate grade for step {i} {module}")
            continue
        seen.add((i, module))
        total = sum(scores.values())
        if 5 < total < 10:
            continue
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
