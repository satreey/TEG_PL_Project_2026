"""KROK 4: Graf copilota (punkt kontrolny 3b: doprecyzowanie, akceptacja, wznowienie)

CEL
    Rozbuduj obsługę statusu "pending_approval" w pełny przepływ pracy (ang. workflow).
    Najpierw uzupełnij wniosek o brakujące informacje (marżę po rabacie), a następnie
    poproś kolejno o decyzję osoby pełniące role wskazane przez politykę. Graf się ZATRZYMUJE
    (interrupt() z LangGraph) i kontynuuje działanie, gdy program wznowi go odpowiedzią.
    To symulacja do nauki: osoba, która odpowiada, odgrywa rolę; nic nie trafia do
    CRM-u i nikt nic nie obiecuje klientowi.

WYNIK
    build_copilot_graph(deps, checkpointer) zwraca skompilowany graf:

        out = graph.invoke({"messages": [HumanMessage(
            "Prześlij do akceptacji rabat 22% dla naszego klienta strategicznego "
            "Carrefour Express; marża po rabacie wynosi 7%.")]}, cfg)
        out["__interrupt__"][0].value
        -> {'type': 'approval', 'role': 'Dyrektor handlowy', 'revision': 1,
            'approvers': ['Dyrektor handlowy', 'CFO'], 'request': {...}}
        out = graph.invoke(Command(resume="approved"), cfg)      # następna pauza: CFO
        out = graph.invoke(Command(resume="approved"), cfg)
        graph.get_state(cfg).values["status"]                     -> 'approved'

WYMAGANIA (sprawdzają je testy)
    - Do wszystkiego, co robi krok 3, użyj ponownie węzłów z kroku 3 (conversation_nodes).
    - Po aktualizacji wniosku: jeśli margin_after_pct to None, a towar nie jest
      wyprzedażą końcówek, ZATRZYMAJ graf przed decyzją, żeby doprecyzować marżę:
          interrupt({"type": "clarification", "field": "margin_after_pct", "question": ...})
      Wartość wznowienia: liczba (marża) albo "cancel". Cokolwiek innego: zapytaj ponownie.
      Liczba uzupełnia bieżącą wersję wniosku (to brakująca informacja, nie zmiana),
      ustawia status "pending_approval" i trafia do "messages" jako wiadomość człowieka
      („Marża po rabacie: 7%”), żeby kolejne tury były rozumiane z jej
      uwzględnieniem.
      Kieruj według wyniku TEJ pauzy: cancel -> koniec; nadal brak -> zapytaj ponownie;
      w przeciwnym razie -> decyzja.
    - Po decyzji: ZATRZYMAJ graf raz dla każdej wymaganej roli, w kolejności
      decision.approvers, z pominięciem ról, które już są w "approvals":
          interrupt({"type": "approval", "role": <rola>, "revision": <revision>,
                     "approvers": <wszystkie role>, "request": <wniosek jako dict>})
      Wartość wznowienia: "approved", "rejected" albo "cancel"; cokolwiek innego:
      zapytaj ponownie. "rejected" -> status "rejected"; "cancel" -> status "cancelled".
      Status to "approved" tylko wtedy, gdy wartość KAŻDEJ wymaganej roli to dokładnie
      "approved" (jeśli tak jest już na starcie, zakończ bez pauzy, z odpowiedzią
      zawierającą „Już zatwierdzone”).
      Każde zakończenie dodaje odpowiedź.
    - Doprecyzowanie i akceptacja to osobne węzły. Wewnątrz nich przed interrupt() nie
      może się wykonać nic, co wywołuje LLM-a albo wywołuje skutki zewnętrzne, np. zapisuje dane: przy wznowieniu
      LangGraph uruchamia zatrzymany węzeł od początku, a zrozumienie wiadomości NIE
      może się wykonać ponownie.
    - Skompiluj graf z podanym mechanizmem zapisu stanu (ang. checkpointer), wymaganym do wznawiania po pauzie.

ZALECANE NARZĘDZIA
    interrupt z langgraph.types; add_conditional_edges; krawędź warunkowa, która
    prowadzi z węzła z powrotem do niego samego. Przykłady: „Przybornik”
    w mini_project_3/README.md.

NA KONIEC SPRAWDŹ KOD POLECENIEM
    uv run pytest mini_project_3/tests/test_step4_copilot_graph.py -v
"""

import math

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from helpers.text_pl import number
from helpers.workflow import CopilotDeps, CopilotState
from mini_project_3.src.step3_conversation_graph import ROUTES, conversation_nodes, route_turn

DECISIONS = ("approved", "rejected", "cancel")


def done(text: str, status: str, **changes) -> dict:
    """Zakończenie pauzy: odpowiedź AIMessage i status."""
    return {"messages": [AIMessage(text)], "status": status, **changes}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clarify(state: CopilotState) -> dict:
    # przed interrupt() tylko bezpieczne operacje: węzeł uruchamia się ponownie przy wznowieniu
    answer = interrupt({"type": "clarification", "field": "margin_after_pct",
                        "question": "Jaka jest marża brutto po rabacie (w %)?"})
    if answer == "cancel":
        return done("Anulowano wniosek.", "cancelled")
    if not is_number(answer):
        return {}  # nieprawidłowa odpowiedź: status bez zmian, zapytaj ponownie
    request = state["request"].model_copy(update={"margin_after_pct": float(answer)})  # brakująca informacja, nie zmiana
    return {"request": request, "status": "pending_approval",
            "messages": [HumanMessage(f"Marża po rabacie: {number(answer)}%")]}


def approve(state: CopilotState) -> dict:
    approvers, approvals = state["decision"].approvers, state.get("approvals") or {}
    waiting = [role for role in approvers if role not in approvals]
    if all(approvals.get(role) == "approved" for role in approvers):
        return done("Już zatwierdzone przez: " + ", ".join(approvers) + ".", "approved")
    role, request = waiting[0], state["request"]
    answer = interrupt({"type": "approval", "role": role, "revision": request.revision,
                        "approvers": approvers, "request": request.model_dump()})
    if answer not in DECISIONS:
        return {}  # nieprawidłowa odpowiedź: zapytaj tę samą rolę ponownie
    if answer == "cancel":
        return done("Anulowano wniosek.", "cancelled")
    approvals = {**approvals, role: answer}
    if answer == "rejected":
        return done(f"Wniosek odrzucony ({role}).", "rejected", approvals=approvals)
    if all(approvals.get(r) == "approved" for r in approvers):
        return done("Zatwierdzone (symulacja): " + ", ".join(approvers) + ".", "approved", approvals=approvals)
    return {"approvals": approvals}  # następna rola


def after_update(state: CopilotState) -> str:
    return {"error": "reply", "pending_clarification": "clarify"}.get(state["status"], "decide")


def after_clarify(state: CopilotState) -> str:
    return {"cancelled": END, "pending_clarification": "clarify"}.get(state["status"], "decide")


def build_copilot_graph(deps: CopilotDeps, checkpointer):
    graph = StateGraph(CopilotState)
    for name, node in {**conversation_nodes(deps), "clarify": clarify, "approve": approve}.items():
        graph.add_node(name, node)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges("understand", route_turn, list(dict.fromkeys(ROUTES.values())))
    graph.add_conditional_edges("update_request", after_update, ["reply", "clarify", "decide"])
    graph.add_conditional_edges("clarify", after_clarify, ["clarify", "decide", END])
    graph.add_conditional_edges("decide", lambda s: END if s["status"] == "error" else "approve", ["approve", END])
    graph.add_conditional_edges("approve", lambda s: "approve" if s["status"] == "pending_approval" else END,
                                ["approve", END])
    for name in ("answer_documents", "answer_policy", "reply"):
        graph.add_edge(name, END)
    return graph.compile(checkpointer=checkpointer)
