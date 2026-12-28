from pathlib import Path
from types import SimpleNamespace
import json

from .webshop_pcms_actor import BoundedShoppingPolicy, product_loop
from .black_box_memory import BlackBoxMemory
from .jev import JevRelevance
from .live_memory import Evidence
from .webshop_checkout import CheckoutConstraints
from .webshop_pcms_actor import CycleRecovery, stored_page, available_decision_action
from .candidate_evidence import option_for_search, representatives, retain_candidate, saved_comparison
from .decision_record import decision_context, save_decision
from .webshop_pcms_actor import entity_move
from .target_action import action_schema, decode_action
from .revisit import saved_fact
from .webshop_pcms_actor import remember_search, original_search_move
import pytest
from .decision_table import DecisionTable
from .webshop_table import TablePolicy


@pytest.mark.parametrize("maximize,leaders", [(True, ["A", "B"]), (False, ["C"])])
def test_decision_table_reloads_and_ranks_only_verified_values(tmp_path, maximize, leaders):
    path = tmp_path / "records.jsonl"
    memory = BlackBoxMemory(path, None, len)
    table = DecisionTable(memory, "routing", 5, "latency", maximize)
    for i, (name, value, status) in enumerate([("A", "10", "eligible"), ("B", "10.0", "eligible"),
            ("C", "2", "eligible"), ("D", "100", "excluded"), ("E", None, "unverified")], 1):
        assert not table.leaders()
        memory.observe(Evidence(name, "tool", f"Latency: {value}", subject=name), verbatim=True)
        table.update(i, i, dict(entity=name, value=value, status=status, sources=[name]))
    restored = DecisionTable(BlackBoxMemory(path, None, len), "routing", 5, "latency", maximize)
    assert restored.rows == table.rows and restored.leaders() == leaders
    assert not DecisionTable(memory, "other", 5, "latency", maximize).leaders()
    with pytest.raises(ValueError):
        table.update(1, 6, dict(status="eligible", sources=["routing-comparison-1-1"]))


def test_executable_table_rechecks_destination_and_budget(tmp_path):
    memory = BlackBoxMemory(tmp_path / "records.jsonl", None, len)
    actor = SimpleNamespace(goal_dict={"preference":"highest-rating", "available_options":["alpha", "beta"]},
                            llm=SimpleNamespace(run=lambda *a, **k: '{"choice":"execute A","reason":"eligible"}'))
    trace = SimpleNamespace(emit=lambda *a, **kw: None)
    checks = CheckoutConstraints("Total must not exceed $12.", "", [])
    policy = TablePolicy(actor, "Choose", memory, 0, checks, trace, 1024)
    def item(key, price, rating):
        state = dict(page_type="item", asin=key)
        page = f"{key}\nPrice: ${price}\nRating: {rating}\n[Buy Now]"
        return state, page, stored_page(0, state, page)
    for index, (state, page, event) in enumerate([item("A", 10, 4), item("B", 15, 5)], 1):
        policy.record(index, index, event, state)
    def move(step, data):
        state, page, source = data
        allowed = ["click[Buy Now]"]
        def bind(command, target):
            return entity_move(command, target, allowed, state, page, {"1":"A"}, checks.check(state, page))
        return policy.next_move(step, state, page, source, allowed, {}, "", bind, original_search_move)
    assert policy.table.leaders() == ["A"]
    assert move(3, item("B", 15, 5))["name"] == "Backtrace"
    assert move(4, item("A", 10, 4))["params"]["button"] == "Buy Now"
    assert move(5, item("A", 13, 4)) is None
    assert policy.commitment is None and not policy.table.leaders()


def test_original_search_uses_first_visible_source_and_exact_id(tmp_path):
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    origins = {}
    state = {"page_type": "search", "page_num": 2, "query_string": "archive / 9", "asins": ["X", "Y"]}
    remember_search(origins, memory, 0, state, "[X] Alpha",)
    remember_search(origins, memory, 0, dict(state, query_string="other"), "[X] Alpha",)
    origin = origins["X"]
    assert set(origins) == {"X"} and origin.query == "archive / 9"
    assert json.loads(memory.events[origin.source].text)["visible_ids"] == ["X"]
    def move(st, page, allowed):
        return original_search_move(origin, "X", st, page, allowed)
    assert move({"page_type": "item", "asin": "Y"}, "[Back to Search]", ["click[Back to Search]"])["params"]["button"] == "Back to Search"
    assert move({"page_type": "init"}, "", ["search[]"])["params"]["product"] == "archive / 9"
    assert move(dict(state, page_num=1, asins=["Y"]), "[Next >]", ["click[Next >]"])["params"]["button"] == "Next >"
    assert move(state, "[Y] similar title", ["click[X]"]) is None
    assert move(dict(state, asins=["Y"]), "[X]", ["click[X]"]) is None
    assert move(state, "[X]", ["click[X]"])["params"]["button"] == "X"


def test_select_target_schema_uses_only_supplied_entities_and_operations():
    operations = ["open_archive"]
    def selection(key):
        return {"action": {"name": "select_target", "target": key, "move": None, "missing": "date"}}
    schema = action_schema(["Beta", "Alpha"], operations)
    alternatives = schema["properties"]["action"]["anyOf"]
    assert alternatives[1]["properties"]["target"]["enum"] == ["Alpha", "Beta"]
    assert len(action_schema([], operations)["properties"]["action"]["anyOf"]) == 1
    assert decode_action(selection("Alpha"), ["Alpha"], operations)[1]["target"] == "Alpha"
    with pytest.raises(ValueError):
        decode_action(selection("Beta"), ["Alpha"], operations)
    with pytest.raises(ValueError):
        decode_action({"action": {"name": "select_target", "argument": "Alpha"}}, ["Alpha"], operations)
    assert decode_action({"action": {"name": "open_archive", "argument": "index"}}, [], operations) == ("open_archive", "index")


def test_missing_fact_uses_matching_entity_and_confirmed_field():
    rows = [Evidence("1", "tool", "Operating temperature: 30 C", subject="lab"),
            Evidence("2", "action", "Operating temperature: 50 C", subject="lab"),
            Evidence("3", "tool", "Operating temperature: 90 C", subject="oven")]
    assert saved_fact(rows, "lab", "operating Temperature") == ("30 C", "1")
    assert saved_fact(rows, "lab", "temperature limit") is None
    rows.append(Evidence("4", "tool", "Operating temperature: 40 C", subject="lab"))
    assert saved_fact(rows, "lab", "operating temperature") is None


def test_revisit_inspection_needs_field_but_commitment_can_navigate():
    keys = ["lab"]
    action = dict(name="select_target", target="lab", purpose="inspect", missing=None, move=None)
    with pytest.raises(ValueError):
        decode_action({"action": action}, keys, [], revisit=True)
    for purpose, missing in (("inspect", "operating temperature"), ("commit", None)):
        action.update(purpose=purpose, missing=missing)
        assert decode_action({"action": action}, keys, [], revisit=True)[1]["purpose"] == purpose


def test_target_is_independent_of_move_and_must_be_observed(tmp_path):
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    observed = Evidence("turn-1-page-3", "tool", "Archive A", subject="A")
    unavailable = lambda command, target: None
    fields = dict(target="A", evidence=["A"], missing="date", move={"wrong": "shape"})
    record = save_decision(memory, 0, 1, json.dumps(fields), observed, resolve_action=unavailable, retain_target=True)
    assert record["candidate"] == "A" and "executable" not in record
    assert memory.events[record["evidence"]["A"]].text == "Archive A"
    assert save_decision(memory, 0, 2, dict(fields, target="unseen"), observed,
                         resolve_action=unavailable, retain_target=True) is None


def test_routes_validate_observed_destination():
    bookmarks = {"2": "A", "3": "B"}
    state = {"page_type": "item", "asin": "B"}
    for wrong in ("Backtrace[3]", "click[Buy Now]", "not an action"):
        binding = entity_move(wrong, "A", ["click[Buy Now]"], state, "[Buy Now]", bookmarks, [])
        assert binding["name"] == "Backtrace" and binding["params"]["step_idx"] == 2
    assert entity_move("Backtrace[3]", "A", [], state, "", {"3": "B"}, []) is None
    assert entity_move("click[B]", "A", ["click[A]", "click[B]"], {"page_type": "search"}, "[A] [B]", {}, []) == {
        "name": "click", "params": {"button": "A"}}
    assert entity_move("click[Buy Now]", "B", ["click[Buy Now]"], state, "[Buy Now]", {}, ["conflict"]) is None


def test_generic_decision_persists_adapter_operation(tmp_path):
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    source = Evidence("turn-1-page-1", "tool", "Archive A", subject="A")
    binding = {"name":"open", "params":{"file":"A"}}
    record = save_decision(memory, 0, 1, "A | A | header | open A", source,
                           resolve_action=lambda cmd,target: binding if (cmd,target)==("open A","A") else None)
    assert record["executable"] == binding and record["on_observation"] == source.id
    assert record["tool_evidence_count"] == 1
    assert save_decision(memory, 0, 2, "A | A | header | open B", source,
                         resolve_action=lambda *args: None) is None


def test_executable_checkout_checks_current_target_and_constraints():
    def resolve(command, candidate="A", conflicts=()):
        return available_decision_action(command, candidate, ["click[Buy Now]"], {"asin":"A"},
                                         "[Buy Now]", {"7":"B"}, conflicts)
    assert resolve("click[Buy Now]")["name"] == "click"
    assert resolve("click[Buy Now]", "B") is None
    assert resolve("click[Buy Now]", conflicts=["over budget"]) is None
    assert resolve("Backtrace[7]")["params"]["step_idx"] == 7
    assert resolve("Backtrace[8]") is None and resolve("search[keyword]") is None


def test_decision_carries_a_sourced_target_across_task_steps(tmp_path):
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    screen = Evidence("turn-1-page-a", "tool", "Archive A. Delay: 12 ms", subject="A")
    assert save_decision(memory, 0, 1, "B | B | none | open B", screen) is None
    chosen = save_decision(memory, 0, 2, "A | A | none | open archive A", screen)
    assert chosen["evidence"] == {"A": "turn-1-decision-source-a"}
    assert memory.events["turn-1-decision-2"].kind == "action"
    tagged = save_decision(memory, 0, 3, "candidate: Option 2 | supporting: [S2] | missing fact: none | next action: open A",
                           screen, candidates={2:{"candidate":"A"}}, citations={"S2":chosen["evidence"]["A"]})
    assert tagged["candidate"] == "A" and tagged["evidence"]["S2"] == chosen["evidence"]["A"]
    context = decision_context("a long background line\nmore details", chosen, "feedback", len, 90)
    assert "open archive A" in context
    assert len(context+"\nfeedback") <= 90
    other = Evidence("turn-2-page-b", "tool", "Archive B", subject="B")
    assert save_decision(memory, 1, 1, "A | A | none | open A", other) is None


def test_repeat_comparison_reads_only_committed_fields_for_retained_identity(tmp_path):
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    options = ["nightly archive", "weekly archive"]
    search = Evidence("search-source", "tool", "X nightly archive")
    retain_candidate(memory, 0, 1, options[0], [("X", options[0])], search, 1)
    for event in [Evidence("turn-1-page-x", "tool", "Latency: 12 ms", subject="X"),
                  Evidence("turn-1-page-x-note", "action", "Latency: 2 ms", subject="X"),
                  Evidence("turn-2-page-x", "tool", "Latency: 6 ms", subject="X")]:
        memory.observe(event, verbatim=True)
    feedback, sources = saved_comparison(memory, 0, options, "latency", 512)
    assert "X | 12 ms [S1]" in feedback and "unresolved | unknown" in feedback
    assert sources == {"S1": "turn-1-page-x"}


def test_retention_uses_request_and_observation_across_domains(tmp_path):
    options = ["compressed hourly archive", "compressed weekly archive"]
    assert option_for_search(options, "compressed archive") is None
    assert option_for_search(options, "hourly archive") == 1
    memory = BlackBoxMemory(tmp_path / "events.jsonl", None, len)
    def show(step, key, title):
        source = Evidence(f"screen-{step}", "tool", f"{key} {title}")
        return retain_candidate(memory, 0, 1, options[0], [(key, title)], source, step)
    assert show(1, "X", "hourly archive")
    assert show(2, "Y", "compressed hourly archive")
    assert not show(3, "Z", "compressed weekly archive")
    assert not show(4, "W", "compressed hourly archive")
    restored = BlackBoxMemory(memory.path, None, len)
    selected = representatives(restored, 0)[1]
    assert selected["candidate"] == "Y" and "Y" in restored.events[selected["source"]].text
    assert not representatives(restored, 1)


def test_checkout_uses_literal_receipt_and_current_price():
    receipt = Evidence("p-receipt", "tool", "Purchase confirmed for Product 1: Blue cable. ASIN X. "
                       "Displayed price $3.25. Selected options: none.")
    checks = CheckoutConstraints("Total spend must not exceed $10.", "Blue excludes Red, Gold.", [receipt])
    state = {"page_type": "item", "asin": "Y"}
    def page(title, price):
        return f"{title}\nPrice: {price}\nRating: 4"
    assert checks.check(state, page("Goldfish", "$6.75")) == []
    assert "p-receipt" in checks.check(state, page("Gold alloy", "$6.75"))[0]
    assert "6.75" in checks.check(state, page("Silver", "$6.76"))[0]
    assert checks.check(state, page("Silver", "$5 - $9"))
    assert checks.check(dict(state, options={"finish": "red"}), page("Silver", "$6.75"))
    assert stored_page(0, state, "page").id != stored_page(0, dict(state, options={"finish": "red"}), "page").id


def test_repeat_exit_redirects_only_between_discoveries():
    recovery = CycleRecovery()
    assert not recovery.returned("home", "search", "list")
    assert not recovery.returned("list", "init", "home")
    assert not recovery.returned("home", "search", "list")
    assert recovery.returned("list", "init", "home")
    assert recovery.next_option([2, 3, 4], 2) == 3
    assert recovery.next_option([2, 3, 4], 2) == 4
    assert recovery.next_option([2, 3, 4], 2) is None
    assert not recovery.returned("list", "item", "new listing")
    assert not recovery.returned("list", "init", "home")


def test_only_retrieved_notes_survive_beyond_immediate_feedback(monkeypatch):
    monkeypatch.setattr("experiments.concept_subspaces.webshop_pcms_actor.write_json", lambda *args: None)
    task = SimpleNamespace(instruction="Find the requested item", completion="active")
    env = SimpleNamespace(sessions={"s": {"page_type": "item"}})
    calls = []
    events = []
    actions = iter([("Store", {"response": "raw note sentinel"}), ("Think", {"response": "next"}),
                    ("Store", {"response": "raw note sentinel rewritten"}), ("Think", {"response": "next"}),
                    ("click", {"button": "Buy Now"})])

    def decide(task, chain):
        calls.append(str(chain))
        name, params = next(actions)
        return SimpleNamespace(name=name, valid=True, params=params)

    def forward(task, action):
        if action.name == "click":
            env.sessions["s"]["page_type"] = "end"
        return "OK"

    env.get_obs = lambda: "live page"
    actor = SimpleNamespace(webshop_env=env, session_id="s", __next_act__=decide, forward=forward,
                            goal_dict={"available_options": []},
                            _stored_context="unavailable MAGE summary", _previous_results="hidden attempt")
    reads = []
    def recall(query, token_limit):
        reads.append(query)
        return {"context": "selected evidence", "delivered_ids": ["prior:0"], "source_lines": ["selected evidence"]}
    def observe(event, *, verbatim):
        assert verbatim
        events.append(event)
    receipt = Evidence("previous-receipt", "tool", "Committed earlier outcome")
    memory = SimpleNamespace(observe=observe, recall=recall, events={receipt.id: receipt}, count_tokens=len)
    trace = SimpleNamespace(before=lambda *a, **k: None, emit=lambda *a, **k: None)
    steps, _ = product_loop(actor, task, "live page", memory, trace, Path("."), 0, 5)
    assert steps == 5 and len(events) == 2 and len(reads) == 1
    assert events[0].kind == "tool" and "live page" in events[0].text
    assert "raw note sentinel" not in events[0].text
    assert events[1].kind == "action"
    assert "selected evidence" in calls[-1] and "raw note sentinel" not in calls[-1]
    assert all(receipt.text in call for call in calls)
    assert all("unavailable MAGE summary" not in call and "hidden attempt" not in call for call in calls)


def test_direct_notes_survive_journal_reload_without_becoming_observations(tmp_path):
    def unexpected_call(*args):
        raise AssertionError("A verbatim event called the writer")

    path = tmp_path / "source.jsonl"
    memory = BlackBoxMemory(path, unexpected_call, len)
    memory.observe(Evidence("n", "action", "Try the smaller size"), verbatim=True)
    memory.observe(Evidence("p", "tool", "Weight: 5", subject="Device"), verbatim=True)
    loaded = BlackBoxMemory(path, unexpected_call, len)
    assert [r.status for r in loaded.records] == ["proposed", "confirmed"]
    assert loaded.events["p"].subject == "Device"
    assert loaded.events["n"].text == "Try the smaller size"


@pytest.mark.parametrize("model", ["typesafe/jev", "typesafe/jev-1.16-20261216"])
def test_jev_cache_includes_source_content_and_query(model):
    calls = []
    def send(payload):
        calls.append(payload)
        return {"model": model, "answers": {"id": {"type": "noul", "noul": 0.8}}}

    trace = SimpleNamespace(emit=lambda *a, **k: None, before=lambda *a, **k: None)
    judge = JevRelevance(SimpleNamespace(system_one=send), trace, cache=True)
    for query, source in [("q", "v"), ("q", "v"), ("q", "new"), ("other", "new")]:
        assert judge(query, "subject", {"id": source}) == {"id": 0.8}
    assert len(calls) == 3


def test_truncated_action_retried_before_execution(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "external/MAGE"))
    monkeypatch.syspath_prepend(str(root / ".venv-mage-author/Lib/site-packages"))
    requests = []
    def complete(messages, **opts):
        requests.append(opts)
        if len(requests) == 1:
            content, reason = 'click[{"button": "Unfin', "length"
        else:
            content, reason = json.dumps({"action": "click", "argument": "Next >", "step": 0}), "stop"
        return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}
    client = SimpleNamespace(complete=complete, reasoning={}, set_scope=lambda *args: None)
    policy = BoundedShoppingPolicy(client, tmp_path, "test", False, action_stop=["\nObservation:"],
                                   action_max_tokens=512)
    assert policy.run("test prompt") == 'click[{"button": "Next >"}]'
    assert len(requests) == 2 and requests[0]["stop"] == ["\nObservation:"]
    assert requests[0]["max_tokens"] == requests[1]["max_tokens"] == 512
    assert "response_schema" in requests[1] and "stop" not in requests[1]
