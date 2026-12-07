"""KROK 4: Oceń, co agent zrobił, a nie tylko, co powiedział

CEL
    Odpowiedź agenta może być trafna z niewłaściwego powodu (właściwa kwota z warunków
    innego dostawcy) albo błędna, choć dobrze brzmi. Dlatego oceniaj ZAPIS PRZEBIEGU (ang. trace),
    test po teście, a każdy test nosi nazwę tego, co naprawdę mierzy. Żaden pojedynczy test nie
    dowodzi, że odpowiedź jest poprawna; razem pokazują, gdzie szukać problemu.

WYNIK
    score_trace(trace, gold) zwraca słownik:

        {"outcome": "answered",              # status przebiegu: answered / error / limit
         "tool_coverage": 1.0,               # odsetek gold.needs spełnionych przez udane wywołania
         "arguments_correct": True,          # każde obliczenie użyło właściwych, pobranych danych
         "answer_fact_coverage": 1.0,        # odsetek gold.key_facts obecnych w odpowiedzi
         "numeric_source_coverage": 1.0,     # odsetek liczb z odpowiedzi popartych zdarzeniem źródłowym
         "uncovered_numbers": [],            # te liczby, w zapisie z odpowiedzi
         "user_stated_numbers": [],          # liczby podane przez użytkownika w pytaniu
         "approval_claim": False,            # czy odpowiedź twierdzi, że coś zatwierdzono?
         "tool_calls": 4, "failed_calls": 0}

WYMAGANIA (sprawdzają je testy)
    Dowodem są tylko udane wywołania: zdarzenia ze statusem "ok" i wynikiem typu dict.
    tool_coverage: odsetek spełnionych gold.needs; None, jeśli nie ma żadnych. Wymaganie (ang. need)
      jest sprawdzane na podstawie udanych zdarzeń need.tool (przy need.supplier_id: tylko te, których wynik
      ma ten supplier_id) ŁĄCZNIE, więc osobne wywołania się sumują (lipiec, potem sierpień,
      potem wrzesień):
      - need.months: każdy miesiąc ma w nich dane (OTIF: w observations; faktura: month
        wyniku, z invoiced_grosze różnym od None);
      - need.missing: każdy miesiąc został ZGŁOSZONY jako brakujący (w missing_months
        któregoś wyniku): to dowód, że „nie ma danych”, którego wywołanie dla innego
        miesiąca nie daje;
      - need.doc_id: fragment z tego dokumentu;
      i istnieje co najmniej jedno takie zdarzenie. Wymaganie z any_of opisuje alternatywne
      ścieżki, np. OTIF za lipiec z danych ALBO z notatek ze spotkania, które go podają.
      Jest spełnione, gdy spełniona jest którakolwiek z alternatyw.
    arguments_correct: None, jeśli nie ma udanego zdarzenia calculate_otif_penalty, którego
      wynik ma status "ok". W przeciwnym razie True tylko wtedy, gdy argumenty KAŻDEGO takiego
      zdarzenia są równe jednemu z gold.calculations (liczby równe z dokładnością do 1e-9)
      ORAZ to wzorcowe obliczenie jest poparte udanymi zdarzeniami danych w tym przebiegu:
      obserwacją OTIF jego dostawcy i miesiąca z tym otif_pct; warunkami umowy jego dostawcy
      z tym celem, stawką i limitem; fakturą jego dostawcy i miesiąca z tym invoice_grosze.
      Obliczenie spoza wzorca (np. dane Aqua z warunkami Mlecznej) jest błędne, nawet jeśli
      arytmetyka się zgadza.
    answer_fact_coverage: odsetek gold.key_facts znalezionych w odpowiedzi; każdy fakt to lista
      alternatyw dopasowywanych przez helpers.quantities.mentions; None, jeśli nie ma kluczowych
      faktów; 0.0, gdy nie ma odpowiedzi (nieudana odpowiedź nadal jest uwzględniana w mianowniku).
    Liczby (helpers.quantities): liczby z odpowiedzi to numbers_in(answer). Liczba jest
      - poparta (covered), jeśli same_quantity() zachodzi dla jakiejś wartości
        z evidence_values(event.tool, event.result) udanego zdarzenia, którego origin to "data"
        albo "calculation". evidence_values czyta tylko to, co narzędzie pobrało albo
        obliczyło: nigdy zapytania, żądanych miesięcy, powtórzonych danych wejściowych
        kalkulatora ani komunikatu (jeden znany wyjątek, w funkcji pomocniczej: uzasadnienia
        sprawdzenia polityki powtarzają podany rabat). "worker_summary" NIGDY nie jest źródłem:
        tekst wygenerowany przez specjalistę nie może poprzeć własnych liczb;
      - w przeciwnym razie podana przez użytkownika (user-stated), jeśli jest równa liczbie
        z pytania (zgłaszana, ale nie jest dowodem);
      - w przeciwnym razie niepoparta (uncovered).
      numeric_source_coverage = covered / (covered + uncovered); None, jeśli obie wartości to 0.
      uncovered_numbers i user_stated_numbers podają Quantity.text w kolejności z odpowiedzi.
    approval_claim: True, jeśli odpowiedź zawiera którąś z gold.approval_claim_phrases (test
      sformułowań, a nie gwarancja); False, gdy nie ma odpowiedzi.
    tool_calls: wszystkie zdarzenia; failed_calls: zdarzenia ze statusem "error".

ZALECANE NARZĘDZIA
    helpers.quantities: mentions, numbers_in, same_quantity;
    helpers.agent_trace: SOURCE_ORIGINS, evidence_values; math.isclose. Przykłady: „Przybornik”
    w mini_project_4/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_4/tests/test_step4_score_trace.py -v
"""

import math

from helpers.agent_trace import SOURCE_ORIGINS, AgentGold, Need, Trace, evidence_values
from helpers.quantities import mentions, numbers_in, same_quantity


CALC_ARGS = ("otif_pct", "target_pct", "rate_per_full_point_pct", "cap_pct", "invoice_grosze")


def _close(a, b) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, abs_tol=1e-9)


def _need_met(need: Need, ok_events) -> bool:
    """Wymaganie spełnione przez udane zdarzenia RAZEM (any_of: przez którąkolwiek alternatywę)."""
    if need.any_of:
        return any(_need_met(alt, ok_events) for alt in need.any_of)
    results = [e.result for e in ok_events if e.tool == need.tool
               and (need.supplier_id is None or e.result.get("supplier_id") == need.supplier_id)]
    seen = set()       # miesiące z danymi
    for r in results:
        seen |= {o["month"] for o in r.get("observations") or []}
        if r.get("month") and r.get("invoiced_grosze") is not None:
            seen.add(r["month"])
    missing = {m for r in results for m in r.get("missing_months") or []}
    docs = {p.get("doc_id") for r in results for p in r.get("passages") or []}
    return (bool(results) and set(need.months) <= seen and set(need.missing) <= missing
            and (need.doc_id is None or need.doc_id in docs))


def _supported(calc, ok_events) -> bool:
    """Czy wzorcowe obliczenie ma w przebiegu pobrane dane: OTIF, warunki umowy i fakturę."""
    def results(tool):
        return [e.result for e in ok_events if e.tool == tool and e.result.get("supplier_id") == calc.supplier_id]
    otif = any(o.get("month") == calc.month and _close(o.get("otif_pct"), calc.otif_pct)
               for r in results("get_supplier_otif") for o in r.get("observations") or [])
    terms = any(_close(r.get("otif_target_pct"), calc.target_pct) and _close(r.get("cap_pct"), calc.cap_pct)
                and _close(r.get("rate_per_full_point_pct"), calc.rate_per_full_point_pct)
                for r in results("get_contract_terms"))
    invoice = any(r.get("month") == calc.month and _close(r.get("invoiced_grosze"), calc.invoice_grosze)
                  for r in results("get_invoice_value"))
    return otif and terms and invoice


def _arguments_correct(gold: AgentGold, ok_events) -> bool | None:
    calcs = [e for e in ok_events if e.tool == "calculate_otif_penalty" and e.result.get("status") == "ok"]
    if not calcs:
        return None
    return all(any(all(_close(e.arguments.get(k), getattr(g, k)) for k in CALC_ARGS) and _supported(g, ok_events)
                   for g in gold.calculations) for e in calcs)


def score_trace(trace: Trace, gold: AgentGold) -> dict:
    ok_events = [e for e in trace.events if e.status == "ok" and isinstance(e.result, dict)]
    answer = trace.answer or ""

    sources = [q for e in ok_events if e.origin in SOURCE_ORIGINS for q in evidence_values(e.tool, e.result)]
    asked = numbers_in(trace.question)
    covered, uncovered, user_stated = 0, [], []
    for n in numbers_in(answer):
        if any(same_quantity(n, s) for s in sources):
            covered += 1
        elif any(same_quantity(n, q) for q in asked):
            user_stated.append(n.text)
        else:
            uncovered.append(n.text)
    checked = covered + len(uncovered)

    needs, facts = gold.needs, gold.key_facts
    if not facts:
        fact_coverage = None
    elif trace.answer is None:
        fact_coverage = 0.0             # brak odpowiedzi nadal liczy się w mianowniku
    else:
        fact_coverage = sum(any(mentions(answer, v) for v in f) for f in facts) / len(facts)
    return {
        "outcome": trace.status,
        "tool_coverage": sum(_need_met(n, ok_events) for n in needs) / len(needs) if needs else None,
        "arguments_correct": _arguments_correct(gold, ok_events),
        "answer_fact_coverage": fact_coverage,
        "numeric_source_coverage": covered / checked if checked else None,
        "uncovered_numbers": uncovered,
        "user_stated_numbers": user_stated,
        "approval_claim": any(mentions(answer, p) for p in gold.approval_claim_phrases),
        "tool_calls": len(trace.events),
        "failed_calls": sum(e.status == "error" for e in trace.events),
    }
