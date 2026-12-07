"""KROK 1: Narzędzia Kovalo udostępnione przez jeden standardowy interfejs: serwer MCP

CEL
    Udostępnij sześć narzędzi tylko do odczytu z Miniprojektu 4 przez serwer MCP. Wtedy każdy
    klient MCP (nasz asystent, MCP Inspector, Claude Desktop) korzysta z tej samej implementacji.
    Logika biznesowa zostaje w funkcjach Miniprojektu 4: każde narzędzie jest tu tylko CIENKĄ
    nakładką, która zwraca rekord z Miniprojektu 4. Dodaj też dwa pozostałe elementy MCP:
    zasoby (ang. resources), czyli dokumenty odczytywane przez klienta na podstawie URI,
    oraz szablon wiadomości do wielokrotnego użycia (ang. prompt).

WYNIK
    build_server(deps) zwraca serwer FastMCP. Przez dowolnego klienta MCP:

        list_tools()   -> search_documents, get_supplier_otif, get_invoice_value, get_contract_terms,
                          calculate_otif_penalty, check_discount_policy, każde z inputSchema
                          ORAZ outputSchema (z typu rekordu), readOnlyHint=True
        call_tool("get_supplier_otif", {"supplier": "SUP-114", "from_month": "2026-08", "to_month": "2026-10"})
                       -> structuredContent = OtifResult(..., missing_months=['2026-10']) jako JSON
        read_resource("kovalo://documents/CON-103")  -> tekst dokumentu CON-103
        read_resource("kovalo://policy/course-v1")   -> kursowa interpretacja polityki rabatowej (YAML)
        get_prompt("supplier_review", {"supplier": "Mleczna Dolina"}) -> jedna wiadomość użytkownika

WYMAGANIA (sprawdzają je testy)
    - FastMCP("kovalo"). Sześć narzędzi ma dokładnie te nazwy i argumenty co w Miniprojekcie 4
      (zob. mini_project_4/src/step3_build_agent.py). Każde jest oznaczone jako tylko do odczytu
      (annotations={"readOnlyHint": True}) i ma docstring, z którego model może skorzystać.
    - Każde narzędzie zwraca REKORD z twoich funkcji Miniprojektu 4, z klasą rekordu jako adnotacją
      typu zwracanego (np. -> OtifResult). Dzięki temu FastMCP publikuje outputSchema i wysyła
      structuredContent. Nie zwracaj zwykłego słownika dict zamiast rekordu. Zależności pochodzą z `deps` (domknięcie), nigdy
      z argumentów narzędzia. search_documents używa k = wartość "retrieval.top_k" z konfiguracji.
    - Szablon zasobu "kovalo://documents/{doc_id}": tekst dokumentu wyszukanego po DOKŁADNYM
      doc_id w katalogu korpusu (config "paths.corpus_catalog"). Wszystko inne (nieznany
      identyfikator, "CON-10[3]", "../x", "CON-101_x.md") zgłasza ValueError: nigdy wzorzec pliku
      ani ścieżka.
    - Zasób "kovalo://policy/course-v1": yaml.safe_dump z sekcji "policy" konfiguracji.
    - Prompt supplier_review(supplier): jedna wiadomość użytkownika z prośbą o warunki umowy tego
      dostawcy, jego ostatni OTIF i ewentualną należną karę umowną, ze źródłem każdej liczby.
    - Nic nie trafia na stdout: przy stdio stdout przenosi wyłącznie komunikaty protokołu.

ZALECANE NARZĘDZIA
    mcp.server.fastmcp.FastMCP (@server.tool, @server.resource, @server.prompt);
    helpers.catalog.load_catalog. Przykłady: „Przybornik” w mini_project_5/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_5/tests/test_step1_build_server.py -v
"""

import yaml
from mcp.server.fastmcp import FastMCP

from helpers.agent_trace import AgentDeps
from helpers.catalog import load_catalog
from helpers.company import (ContractTermsResult, InvoiceResult, OtifResult, PenaltyCalculation, PolicyCheck,
                             SearchResult)
from mini_project_4.src import step1_read_company_data as data_tools
from mini_project_4.src import step2_compute_and_search as compute_tools

READ_ONLY = {"readOnlyHint": True}


def build_server(deps: AgentDeps) -> FastMCP:
    """Serwer MCP Kovalo: sześć cienkich nakładek na funkcje z Miniprojektu 4 (tylko do odczytu),
    dokumenty korpusu i polityka jako zasoby oraz prompt supplier_review. deps są domknięte w funkcjach,
    więc klient widzi tylko nazwę, docstring i argumenty każdego narzędzia."""
    config, data, store = deps.config, deps.data, deps.store
    top_k = config.get("retrieval.top_k")
    corpus_dir = config.path("paths.corpus_dir")
    files = {row["doc_id"]: row["file"] for row in load_catalog(config.path("paths.corpus_catalog")).values()}
    server = FastMCP("kovalo", log_level="WARNING")      # logi FastMCP idą na stderr, nigdy na stdout

    # --- narzędzia: wywołuje je model -------------------------------------------------------------

    @server.tool(annotations=READ_ONLY)
    def search_documents(question: str) -> SearchResult:
        """Przeszukuje dokumenty Kovalo (umowy, polityki, protokoły) i zwraca najtrafniejsze fragmenty
        z doc_id i chunk_id. question: pytanie lub fraza w języku naturalnym."""
        return compute_tools.search_documents(store, question, top_k)

    @server.tool(annotations=READ_ONLY)
    def get_supplier_otif(supplier: str, from_month: str, to_month: str) -> OtifResult:
        """Zwraca miesięczny OTIF dostawcy (observations: month, otif_pct w %) oraz missing_months,
        dla których brak danych. supplier: identyfikator (np. SUP-114) albo nazwa dostawcy;
        from_month, to_month: miesiące YYYY-MM (włącznie)."""
        return data_tools.get_supplier_otif(data, supplier, from_month, to_month)

    @server.tool(annotations=READ_ONLY)
    def get_invoice_value(supplier: str, month: str) -> InvoiceResult:
        """Zwraca zafakturowaną wartość dostawcy za miesiąc w groszach (invoiced_grosze, PLN).
        supplier: identyfikator (np. SUP-114) albo nazwa dostawcy; month: YYYY-MM."""
        return data_tools.get_invoice_value(data, supplier, month)

    @server.tool(annotations=READ_ONLY)
    def get_contract_terms(supplier: str) -> ContractTermsResult:
        """Zwraca warunki OTIF z umowy dostawcy: source_doc_id, otif_target_pct, penalty_clause,
        rate_per_full_point_pct, cap_pct (albo status not_applicable / unknown_supplier).
        supplier: identyfikator (np. SUP-114) albo nazwa dostawcy."""
        return data_tools.get_contract_terms(data, supplier)

    @server.tool(annotations=READ_ONLY)
    def calculate_otif_penalty(otif_pct: float, target_pct: float, rate_per_full_point_pct: float,
                               cap_pct: float, invoice_grosze: int) -> PenaltyCalculation:
        """Deterministycznie liczy karę OTIF: rate_per_full_point_pct za każdy pełny punkt poniżej celu,
        najwyżej cap_pct faktury. Zwraca m.in. full_points, penalty_pct i penalty_grosze.
        otif_pct, target_pct, rate_per_full_point_pct, cap_pct: procenty (np. 94.6);
        invoice_grosze: wartość faktury w groszach (liczba całkowita)."""
        return compute_tools.calculate_otif_penalty(otif_pct, target_pct, rate_per_full_point_pct, cap_pct,
                                                    invoice_grosze)

    @server.tool(annotations=READ_ONLY)
    def check_discount_policy(discount_pct: float, margin_after_pct: float | None = None,
                              clearance: bool = False, strategic_account: bool = False,
                              competitor_offer: bool = False, contractual_volume_rebate: bool = False) -> PolicyCheck:
        """Sprawdza politykę rabatową POL-001 i zwraca, kto musi zatwierdzić rabat (approvers, reasons).
        Niczego nie zatwierdza. discount_pct: rabat w %; margin_after_pct: marża po rabacie w % (lub brak);
        clearance, strategic_account, competitor_offer, contractual_volume_rebate: true/false
        (wyprzedaż, klient strategiczny, oferta konkurencji, rabat wolumenowy z umowy)."""
        return compute_tools.check_discount_policy(config, discount_pct, margin_after_pct, clearance,
                                                   strategic_account, competitor_offer, contractual_volume_rebate)

    # --- zasoby: czyta je aplikacja, wskazując URI ---------------------------------------------------

    @server.resource("kovalo://documents/{doc_id}", mime_type="text/markdown")
    def document(doc_id: str) -> str:
        """Pełny tekst dokumentu z korpusu Kovalo, wskazanego dokładnym doc_id (np. CON-103)."""
        if doc_id not in files:                       # dokładny identyfikator z katalogu, nigdy wzorzec ani ścieżka
            raise ValueError(f"nieznany dokument {doc_id!r}")
        return (corpus_dir / files[doc_id]).read_text(encoding="utf-8")

    @server.resource(f"kovalo://policy/{config.get('policy.version')}", mime_type="application/yaml")
    def policy() -> str:
        """Kursowa interpretacja polityki rabatowej POL-001 (sekcja policy konfiguracji) jako YAML."""
        return yaml.safe_dump(config.get("policy"), allow_unicode=True, sort_keys=False)

    # --- prompt: wybiera go użytkownik --------------------------------------------------------------

    @server.prompt()
    def supplier_review(supplier: str) -> str:
        """Przegląd dostawcy: warunki umowy, ostatni OTIF i ewentualna kara umowna, ze źródłami."""
        return (f"Przygotuj przegląd dostawcy {supplier}: podaj warunki OTIF z jego umowy, jego ostatni "
                f"miesięczny OTIF i ewentualną należną karę umowną. Przy każdej liczbie podaj jej źródło "
                f"(doc_id umowy albo dane firmy lub obliczenie z narzędzia).")

    return server
