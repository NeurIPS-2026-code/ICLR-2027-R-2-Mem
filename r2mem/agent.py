from gam import ReflectionDecision, ResearchAgent, Result, SearchPlan
from gam.prompts import Integrate_PROMPT

from .common import condition, prompt, schema


def fit_pages(hits, template, question, notes, tokenizer):
    lines = []
    for i, h in enumerate(hits, 1):
        page = f"({h.page_id})" if h.page_id else ""
        lines.append(f"{i}. [{h.source}]{page} {h.snippet}")
    size = len(lines)
    if tokenizer and sum(map(len, lines)) > 20000:

        def fits(k):
            text = template.format(
                question=question, result=notes, evidence_context="\n".join(lines[:k])
            )
            messages = [{"role": "user", "content": text}]
            return (
                len(
                    tokenizer.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True
                    )
                )
                <= 30720
            )

        if not fits(size):
            low, high = 0, size
            while high - low > 1:
                k = (low + high) // 2
                if fits(k):
                    low = k
                else:
                    high = k
            size = max(1, low)
    return size, "\n".join(lines[:size])


class Search(ResearchAgent):
    def __init__(self, memory, pages, tools, generator, page_tokenizer=None):
        super().__init__(
            memory_store=memory, page_store=pages, generator=generator, retrievers={}, max_iters=3
        )
        self.retrievers = tools
        self.page_tokenizer = page_tokenizer
        self.page_counts = []
        self.routing = []

    def _integrate(self, hits, result, question):
        k, _ = fit_pages(hits, Integrate_PROMPT, question, result.content, self.page_tokenizer)
        self.page_counts.append([len(hits), k])
        return super()._integrate(hits[:k], result, question)


class R2Mem(Search):
    def __init__(self, *args, bank, **kwargs):
        super().__init__(*args, **kwargs)
        self.bank = bank

    def _rules(self, module, question, result=None):
        template = prompt("situation_" + module.lower())
        text = template.format(query=question, memory=result)
        response = self.generator.generate_single(prompt=text, schema=schema("situation"))
        situation = response["json"]["situation"]
        key = condition(question, None if result is None else result.content)
        rules, hits = self.bank.retrieve(module, situation, key)
        self.routing.append({"module": module, "situation": situation, "selected": hits})
        return rules

    def _json(self, text, allow_list=False):
        data = self.generator.generate_single(prompt=text, schema=True)["json"]
        if allow_list and isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            raise TypeError("Expected a JSON object")
        return data

    def _planning(self, request, memory_state):
        rules = self._rules("Planning", request)
        memory = "\n".join(f"Page {i}: {x}" for i, x in enumerate(memory_state.abstracts))
        text = prompt("planning").format(
            request=request, memory=memory or "No memory currently.", experience=rules
        )
        try:
            return SearchPlan(**self._json(text))
        except (ValueError, TypeError):
            return SearchPlan()

    def _integrate(self, hits, result, question):
        template = prompt("integration")
        k, context = fit_pages(hits, template, question, result.content, self.page_tokenizer)
        self.page_counts.append([len(hits), k])
        text = template.format(
            question=question,
            result=result.content,
            evidence_context=context[:116000] or "no search outcome",
        )
        try:
            data = self._json(text)
            sources = [str(x) for x in data.get("sources") or [] if x is not None]
            return Result(
                content=data.get("content", ""),
                sources=sources or [h.page_id for h in hits[:k] if h.page_id],
            )
        except (ValueError, TypeError):
            return result

    def _reflection(self, request, result):
        rules = self._rules("Reflection", request, result)
        fields = {"request": request, "result": result.content, "experience": rules}
        try:
            check = self._json(prompt("reflection").format(**fields), allow_list=True)
            if check.get("enough"):
                return ReflectionDecision(enough=True)
            requests = self._json(prompt("followup").format(**fields), allow_list=True).get(
                "new_requests"
            )
            followup = " ".join(requests) if requests and isinstance(requests, list) else None
            return ReflectionDecision(enough=False, new_request=followup)
        except (ValueError, TypeError):
            return ReflectionDecision(enough=True)
