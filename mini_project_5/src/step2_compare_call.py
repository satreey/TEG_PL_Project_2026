"""KROK 2: Zgodność wyników: czy ścieżka przez MCP zwraca dokładnie to samo co wywołanie bezpośrednie?

CEL
    To samo wywołanie, wykonane bezpośrednio (funkcja z Miniprojektu 4) i przez serwer MCP, musi
    dać ten sam rekord: te same pola, te same wartości, te same typy JSON. Jeśli tak nie jest,
    nakładka albo transport coś zmieniły. Trzeba wtedy wiedzieć, CO się zmieniło, i to na tyle
    dokładnie, żeby dało się to naprawić. Zgodność sprawdza połączenie (nakładkę i transport), nie
    odpowiedź biznesową: dwie ścieżki, które korzystają z tej samej błędnej funkcji, zgadzają się
    idealnie. Dlatego odpowiedzi nadal ocenia wzorzec z Miniprojektów 3 i 4.

WYNIK
    compare_call(direct, mcp) porównuje dwa rekordy JSON i wymienia każdą różnicę:

        compare_call({"invoiced_grosze": 18240000, "currency": "PLN"},
                     {"invoiced_grosze": 182400.0, "currency": "PLN", "note": "x"})
        -> {"same": False,
            "differences": [{"path": "invoiced_grosze", "kind": "unit", "direct": 18240000, "mcp": 182400.0},
                            {"path": "note", "kind": "extra", "direct": None, "mcp": "x"}]}

WYMAGANIA (sprawdzają je testy)
    Porównuj odpowiadające sobie elementy obu rekordów (słowniki po kluczach, listy po pozycjach; ścieżki w rodzaju
    "observations[1].otif_pct"). Każda różnica to jeden słownik z polami path, kind, direct i mcp
    (None tam, gdzie po danej stronie nic nie ma). Rodzaje (kind), w tej kolejności pierwszeństwa:
    - "missing": jest w direct, brak w mcp (dotyczy też elementu listy); "extra": odwrotnie;
    - "unit": pole, którego nazwa kończy się na "_grosze", gdy wartość mcp nie jest int albo
      mcp x 100 == direct (nakładka zamieniła grosze na złotówki). Wartość true/false w formacie JSON nie jest
      tu int, choć w Pythonie bool jest podklasą int (isinstance(True, int) daje True).
      "unit" ma pierwszeństwo przed "type": invoiced_grosze 18240000 wobec 18240000.0 to "unit",
      bo pole groszowe przyszło jako float;
    - "type": wartości różnią się tylko typem JSON: 97 vs 97.0, "5" vs 5, true vs 1, null vs "None".
      Ściśle: reprezentacja jest częścią kontraktu, więc to są różnice, nigdy „to samo”;
    - "changed": każda inna różnica (zagnieżdżone słowniki i listy przechodzisz, nie porównujesz
      w całości).
    Różnice podawaj w kolejności pól w direct, a potem nadmiarowe pola z mcp.
    "same" ma wartość True tylko wtedy, gdy nie ma różnic. Danych wejściowych nigdy nie modyfikuj.

ZALECANE NARZĘDZIA
    Zwykły Python: prosta funkcja rekurencyjna. Przykłady: „Przybornik” w mini_project_5/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_5/tests/test_step2_compare_call.py -v
"""


from copy import deepcopy

_ABSENT = object()   # po tej stronie nie ma elementu (to coś innego niż null w JSON)


def compare_call(direct, mcp) -> dict:
    differences = _diff(direct, mcp, "")
    return {"same": not differences, "differences": differences}


def _diff(direct, mcp, path: str) -> list[dict]:
    """Różnice między dwiema wartościami JSON pod ścieżką `path`; słowniki i listy przechodzi rekurencyjnie."""
    if direct is _ABSENT or mcp is _ABSENT:
        return [_entry(path, "missing" if mcp is _ABSENT else "extra", direct, mcp)]
    if isinstance(direct, dict) and isinstance(mcp, dict):
        return _children(direct, mcp, lambda key: f"{path}.{key}" if path else str(key))
    if isinstance(direct, list) and isinstance(mcp, list):
        return _children(dict(enumerate(direct)), dict(enumerate(mcp)), lambda i: f"{path}[{i}]")
    if type(direct) is type(mcp) and direct == mcp:      # typ JSON i wartość identyczne
        return []
    if path.endswith("_grosze") and (type(mcp) is not int or mcp * 100 == direct):   # bool to nie int
        kind = "unit"
    elif direct == mcp or str(direct) == str(mcp):       # 97 vs 97.0, True vs 1, "5" vs 5, None vs "None"
        kind = "type"
    else:
        kind = "changed"
    return [_entry(path, kind, direct, mcp)]


def _children(direct: dict, mcp: dict, child_path) -> list[dict]:
    """Porównuje elementy po kluczach: najpierw w kolejności direct, potem nadmiarowe z mcp."""
    keys = list(direct) + [key for key in mcp if key not in direct]
    return [d for key in keys for d in _diff(direct.get(key, _ABSENT), mcp.get(key, _ABSENT), child_path(key))]


def _entry(path: str, kind: str, direct, mcp) -> dict:
    """Jedna różnica; kopie wartości, żeby wynik nie dzielił obiektów z danymi wejściowymi."""
    side = lambda value: None if value is _ABSENT else deepcopy(value)
    return {"path": path, "kind": kind, "direct": side(direct), "mcp": side(mcp)}
