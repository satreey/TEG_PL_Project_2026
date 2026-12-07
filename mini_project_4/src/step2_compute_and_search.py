"""KROK 2: Kalkulator, sprawdzenie polityki rabatowej i wyszukiwanie w dokumentach

CEL
    Trzy kolejne narzędzia. Kalkulator liczy karę umowną dokładnie i pokazuje każdą wartość
    pośrednią, więc każdą kwotę w odpowiedzi da się powiązać z obliczeniem. Kalkulator tylko
    liczy: to, czy kara się NALEŻY, zależy od umowy (warunki z kroku 1). Sprawdzenie polityki
    korzysta z twojego silnika reguł z Miniprojektu 3, tylko do odczytu. Wyszukiwanie zwraca
    surowe fragmenty z ich identyfikatorami: odpowiedź generuje agent, bez dodatkowego
    wywołania LLM-a wewnątrz narzędzia wyszukiwania.

WYNIK
        calculate_otif_penalty(otif_pct=94.6, target_pct=97, rate_per_full_point_pct=2,
                               cap_pct=10, invoice_grosze=18240000)
        -> PenaltyCalculation(status='ok', otif_pct=94.6, target_pct=97.0, rate_per_full_point_pct=2.0,
                              cap_pct=10.0, invoice_grosze=18240000, shortfall_points=2.4, full_points=2,
                              penalty_pct_uncapped=4.0, penalty_pct=4.0, penalty_grosze=729600, currency='PLN')

        check_discount_policy(config, discount_pct=22, margin_after_pct=7, strategic_account=True)
        -> PolicyCheck(status='ok', approvers=['Dyrektor handlowy', 'CFO'], reasons=[...],
                       version='course-v1', margin_checked=True, partial=False)

        search_documents(store, "Jaką karę płaci Mleczna Dolina za lipiec i dlaczego?", k=3)
        -> SearchResult(status='ok', query='Jaką karę płaci Mleczna Dolina za lipiec i dlaczego?',
                        passages=[Passage(doc_id='CON-101', chunk_id='CON-101#ctx003', text='...'), ...])

WYMAGANIA (sprawdzają je testy)
    calculate_otif_penalty(otif_pct, target_pct, rate_per_full_point_pct, cap_pct, invoice_grosze):
    - dokładna arytmetyka dziesiętna (Decimal(str(x)), bez działań arytmetycznych na typie float): 97 - 94,6 to
      2,4 punktu, a nie 2,4000000000000057;
    - shortfall_points = cel - OTIF, nigdy poniżej 0; full_points = jego część całkowita
      (brak 0,99 -> 0; dokładnie 1,0 -> 1);
    - penalty_pct_uncapped = full_points x stawka; penalty_pct = mniejsza z tej wartości i cap_pct;
    - penalty_grosze = invoice_grosze x penalty_pct / 100, zaokrąglone do pełnych groszy
      w górę od połowy (HALF UP), raz, na samym końcu (helpers.quantities.round_grosze):
      125 groszy x 2% = 2,5 -> 3 (round() w Pythonie dałoby 2: zaokrągla połówki do parzystej);
    - wynik powtarza dane wejściowe;
    - "invalid_request" (z message, bez kary), jeśli brakuje którejś wartości, nie jest liczbą
      (wartość logiczna True/False też nie jest liczbą, choć w Pythonie bool dziedziczy po int)
      albo nie jest skończona, OTIF lub cel wychodzi poza zakres 0–100, stawka jest ujemna, limit wychodzi
      poza 0–100 albo faktura nie jest całkowitą liczbą groszy >= 0.
      Komunikat nie może zależeć od tego, czy liczbę przekazano jako int, czy jako float (101
      i 101.0 dają ten sam komunikat): Miniprojekt 5 przesyła te wartości przez MCP, który
      może je przekonwertować.
    check_discount_policy(config, discount_pct, margin_after_pct=None, clearance=False,
                          strategic_account=False, competitor_offer=False,
                          contractual_volume_rebate=False):
    - wywołaj required_approvers z Miniprojektu 3 i przepisz approvers, reasons, version
      i margin_checked; partial ma wartość True, gdy marża była nieznana (minimalnej marży
      nie sprawdzono);
    - rabat wolumenowy z umowy z klientem to "out_of_scope": według POL-001 takie rabaty
      podlegają procesowi warunków kredytowych i handlowych, a nie tej polityce;
    - nieprawidłowe dane (required_approvers zgłasza ValueError) -> "invalid_request" z jego
      komunikatem;
    - nigdy niczego nie zatwierdza (mówi o tym pole note rekordu).
    search_documents(store, question, k):
    - wyszukiwanie z Miniprojektu 1 w store; każde trafienie jako Passage z doc_id, chunk_id
      i tekstem, od najlepszego; "no_results", jeśli nic nie znaleziono; "invalid_request"
      dla pustego pytania.

ZALECANE NARZĘDZIA
    decimal.Decimal; helpers.quantities.round_grosze; required_approvers z Miniprojektu 3;
    search z Miniprojektu 1. Przykłady: „Przybornik” w mini_project_4/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_4/tests/test_step2_compute_and_search.py -v
"""

import math
from decimal import Decimal

from helpers.company import Passage, PenaltyCalculation, PolicyCheck, SearchResult
from helpers.config import Config
from helpers.quantities import round_grosze
from helpers.workflow import DiscountRequest
from mini_project_1.src.step5_search import search
from mini_project_3.src.step1_required_approvers import required_approvers


def _number_error(name: str, value, low: float | None, high: float | None) -> str | None:
    """Komunikat błędu albo None. Bez powtarzania wartości: 101 i 101.0 dają ten sam komunikat."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return f"{name} musi być skończoną liczbą"
    if (low is not None and value < low) or (high is not None and value > high):
        return f"{name} musi być liczbą od {low} do {high}" if high is not None else f"{name} nie może być ujemne"
    return None


def calculate_otif_penalty(otif_pct: float, target_pct: float, rate_per_full_point_pct: float,
                           cap_pct: float, invoice_grosze: int) -> PenaltyCalculation:
    errors = [_number_error("otif_pct", otif_pct, 0, 100), _number_error("target_pct", target_pct, 0, 100),
              _number_error("rate_per_full_point_pct", rate_per_full_point_pct, 0, None),
              _number_error("cap_pct", cap_pct, 0, 100), _number_error("invoice_grosze", invoice_grosze, 0, None)]
    if not errors[-1] and not float(invoice_grosze).is_integer():
        errors[-1] = "invoice_grosze musi być całkowitą liczbą groszy"
    if message := next((e for e in errors if e), None):
        return PenaltyCalculation(status="invalid_request", message=message)

    otif, target, rate, cap = (Decimal(str(x)) for x in (otif_pct, target_pct, rate_per_full_point_pct, cap_pct))
    invoice = int(invoice_grosze)
    shortfall = max(target - otif, Decimal(0))
    full_points = int(shortfall)                      # część całkowita: 0,99 -> 0
    uncapped = full_points * rate
    pct = min(uncapped, cap)
    return PenaltyCalculation(
        status="ok", otif_pct=float(otif), target_pct=float(target), rate_per_full_point_pct=float(rate),
        cap_pct=float(cap), invoice_grosze=invoice, shortfall_points=float(shortfall), full_points=full_points,
        penalty_pct_uncapped=float(uncapped), penalty_pct=float(pct),
        penalty_grosze=round_grosze(invoice * pct / 100))   # jedno zaokrąglenie, na końcu


def check_discount_policy(config: Config, discount_pct: float, margin_after_pct: float | None = None,
                          clearance: bool = False, strategic_account: bool = False,
                          competitor_offer: bool = False, contractual_volume_rebate: bool = False) -> PolicyCheck:
    if contractual_volume_rebate:
        return PolicyCheck(status="out_of_scope", message=(
            "rabat wolumenowy z umowy z klientem nie podlega tej polityce: według POL-001 przechodzi przez "
            "proces warunków kredytowych i handlowych"))
    try:
        request = DiscountRequest(discount_pct=discount_pct, margin_after_pct=margin_after_pct, clearance=clearance,
                                  strategic_account=strategic_account, competitor_offer=competitor_offer)
        decision = required_approvers(request, config)
    except ValueError as error:                       # także ValidationError z pydantic
        return PolicyCheck(status="invalid_request", message=str(error))
    return PolicyCheck(status="ok", approvers=decision.approvers, reasons=decision.reasons,
                       version=decision.version, margin_checked=decision.margin_checked,
                       partial=not decision.margin_checked)


def search_documents(store, question: str, k: int) -> SearchResult:
    if not isinstance(question, str) or not question.strip():
        return SearchResult(status="invalid_request", query=str(question or ""), message="pytanie nie może być puste")
    passages = [Passage(doc_id=doc.metadata["doc_id"], chunk_id=doc.metadata["chunk_id"], text=doc.page_content)
                for doc, _score in search(store, question, k)]
    if not passages:
        return SearchResult(status="no_results", query=question, message="nie znaleziono fragmentów")
    return SearchResult(status="ok", query=question, passages=passages)
