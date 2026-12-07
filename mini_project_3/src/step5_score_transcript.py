"""KROK 5: Ocena zapisu rozmowy, etap po etapie

CEL
    Błędy mogą wystąpić na różnych etapach przepływu pracy (ang. workflow): LLM źle odczyta wiadomość, stan
    wniosku zostanie źle zaktualizowany, polityka wskaże złe role, graf zatrzyma się
    bez potrzeby albo skończy w złym statusie. Oceń każdy etap osobno, na podstawie
    odpowiedzi wzorcowych sprawdzonych ręcznie – nigdy na podstawie własnego silnika
    reguł, który mógłby popełnić ten sam błąd po obu stronach porównania.

WYNIK
    score_transcript(turns, gold) zwraca słownik par [trafne, ocenione]:

        {"route": [12, 13], "fields": [10, 13], "request": [7, 8], "approvers": [9, 9],
         "pauses": [12, 13], "status": [12, 13], "errors": 1, "details": [...]}

    (przykładowe liczby, niezwiązane z przebiegiem referencyjnym)

WYMAGANIA (sprawdzają je testy)
    turns: wpisy zapisu rozmowy z helpers.workflow.run_turn (w kolejności); gold:
    odpowiadające im słowniki "expect" z data/eval/mini_project_3_dialogues.yaml,
    w tej samej kolejności. Różne długości -> ValueError (każde porównanie byłoby
    przesunięte).
    Słownik wzorca może zawierać: kind, fields (słownik pól Turn), request (słownik pól
    DiscountRequest), approvers, pauses, status. Oceniaj wymiar tylko w turach, których
    wzorzec go zawiera, i licz je wszystkie w mianowniku – także tury, w których program
    zawiódł. Każdy wpis zapisu rozmowy to słownik; entry["turn"] to zrozumienie
    wiadomości (słownik albo None, jeśli się nie udało), entry["request"] to wniosek
    (słownik albo None):
    - route: entry["turn"]["kind"] == kind ze wzorca
    - fields: każde wymienione pole jest równe entry["turn"][field]
    - request: każde wymienione pole jest równe entry["request"][field] (brak
      wniosku -> źle)
    - approvers: entry["approvers"], te same role w tej samej kolejności
    - pauses: entry["pauses"], ta sama lista par [type, rola-albo-pole], w tej samej
      kolejności
    - status: entry["status"] równy statusowi ze wzorca
    Liczby są równe, gdy różnią się o mniej niż 0,01. "errors" liczy wpisy, których
    status to "error" albo których kind to "error" (spośród wszystkich tur).
    "details": jeden słownik na turę z wymiarami, które były błędne.

ZALECANE NARZĘDZIA
    Zwykły Python. Przykłady: „Przybornik” w mini_project_3/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_3/tests/test_step5_score_transcript.py -v
"""


DIMENSIONS = ("route", "fields", "request", "approvers", "pauses", "status")


def _same(a, b) -> bool:
    """Liczby porównujemy z tolerancją 0,01; wszystko inne dokładnie."""
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) < 0.01
    return a == b


def _fields_match(expected: dict, actual: dict | None) -> bool:
    return actual is not None and all(_same(v, actual.get(k)) for k, v in expected.items())


def _check(dim: str, want, entry: dict) -> bool:
    turn = entry.get("turn") or {}
    if dim == "route":
        return turn.get("kind") == want
    if dim == "fields":
        return _fields_match(want, entry.get("turn"))
    if dim == "request":
        return _fields_match(want, entry.get("request"))
    if dim == "approvers":
        return list(entry.get("approvers") or []) == list(want)
    if dim == "pauses":
        return [list(p) for p in entry.get("pauses") or []] == [list(p) for p in want]
    return entry.get("status") == want


def score_transcript(turns: list[dict], gold: list[dict]) -> dict:
    if len(turns) != len(gold):
        raise ValueError(f"zapis rozmowy ma {len(turns)} tur, a wzorzec {len(gold)}")
    score = {dim: [0, 0] for dim in DIMENSIONS}
    details = []
    for entry, expect in zip(turns, gold):
        wrong = []
        for dim in DIMENSIONS:
            key = "kind" if dim == "route" else dim
            if key not in expect:
                continue
            score[dim][1] += 1
            if _check(dim, expect[key], entry):
                score[dim][0] += 1
            else:
                wrong.append(dim)
        details.append({"wrong": wrong})
    errors = sum(e.get("status") == "error" or (e.get("turn") or {}).get("kind") == "error" for e in turns)
    return {**score, "errors": errors, "details": details}
