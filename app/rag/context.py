from app.analytics.stats import top_drivers, compare_drivers
from app.rag.router import route


def build_context(question, finder, results, retriever, k=5):
    plan = route(question, finder)
    intent = plan["intent"]
    facts, sources = [], []

    if intent == "out_of_range":
        facts.append(
            f"The dataset only covers seasons {finder.first_year} to {finder.last_year}. "
            "The question refers to a year outside that range, so it cannot be answered."
        )

    elif intent == "unsupported":
        facts.append("This question asks for a ranking of teams/constructors, "
                     "which this system cannot compute yet.")

    elif intent == "ranking":
        year = plan["years"][0] if plan["years"] else None
        rows = top_drivers(results, plan["metric"], plan["n"], year)
        scope = f"in {year}" if year else f"across all seasons ({finder.first_year}-{finder.last_year})"
        lines = [f"{i}. {r['driver']}: {r[plan['metric']]}" for i, r in enumerate(rows, 1)]
        text = f"Top {len(rows)} drivers by {plan['metric']} {scope}:\n" + "\n".join(lines)
        if plan["metric"] == "points" and not year:
            text += "\nNote: points systems changed over the years, so career totals are not directly comparable."
        facts.append(text)
        sources.append("pandas:top_drivers")

    elif intent == "compare":
        a, b = plan["drivers"][:2]
        for name in (a, b):
            doc = retriever.get(f"driver:{name}")
            if doc:
                facts.append(doc["text"])
                sources.append(doc["id"])
        c = compare_drivers(results, a, b)
        facts.append(
            f"Head-to-head: {a} and {b} both took part in {c['shared_races']} races, and both "
            f"were classified in {c['both_classified']}. {a} finished ahead in "
            f"{c['a_finished_ahead']} of them and {b} in {c['b_finished_ahead']}."
        )
        sources.append("pandas:compare_drivers")

    else:  # lookup: documents for detected entities first, then BM25 fills the rest
        ids = ([f"driver:{d}" for d in plan["drivers"]]
               + [f"constructor:{c}" for c in plan["constructors"]]
               + [f"season:{y}" for y in plan["years"]])
        docs = [d for d in (retriever.get(i) for i in ids) if d]
        seen = {d["id"] for d in docs}

        has_entities = bool(plan["drivers"] or plan["constructors"])
        year_strs = [str(y) for y in plan["years"]]

        for hit in retriever.search(question, k=15):
            if len(docs) >= k:
                break
            if hit["id"] in seen:
                continue
            if year_strs and not any(y in hit["text"] for y in year_strs):
                continue  # a year was asked for, so skip documents from other years
            if has_entities and not year_strs:
                continue  # entity documents already answer this, so don't pad
            docs.append(hit)
            seen.add(hit["id"])

        facts += [d["text"] for d in docs]
        sources += [d["id"] for d in docs]
    
    return {"intent": intent, "plan": plan, "facts": facts, "sources": sources}