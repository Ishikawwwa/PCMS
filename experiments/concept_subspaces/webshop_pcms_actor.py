"""Use the released WebShop actor prompt and parser with a single PCMS memory."""

import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from tokenizers import Tokenizer
import yaml

from constraint_memory.config import verify_tokenizer
from constraint_memory.secrets import load_env, redact
from .black_box_memory import BlackBoxMemory
from .candidate_evidence import option_for_search, representatives, retain_candidate, saved_comparison
from .decision_record import THINK_FORMAT, decision_context, save_decision
from .target_action import action_schema, decode_action
from .revisit import SearchOrigin, normalized, saved_fact
from .jev import JEV_MODEL, JevRelevance
from .lab_trace import LabPolzaClient, LabStopped, LabTrace
from .live_memory import Evidence
from .run_live import ROOT, append_json, polza_json, write_json
from .run_mage_travel import MAGE_COMMIT, MagePolza
from .run_webshop_pilot import (
    BundleTrace, CATALOG_REVISION, MAX_STEPS, MEMORY_TOKENS, PILOT_SEED, SHOPPING_SHA256,
    save_purchase_evidence,
)
from .webshop_decisions import DecisionEvidence
from .webshop_checkout import CheckoutConstraints
from .webshop_table import TablePolicy


class BoundedShoppingPolicy(MagePolza):
    def run(self, prompt, system_prompt=None, *, response_schema=None):
        from agentcore.agents.agent_utils import parse_action

        text = super().run(prompt, system_prompt, response_schema=response_schema)
        if response_schema is not None or self.last_finish_reason != "length" or parse_action(text)[2]:
            return text
        # A clipped action has not touched the storefront. Ask once for a compact
        # complete action using the same evidence and log both provider charges.
        schema = {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["click", "search", "Think", "Store", "Finish", "Backtrace"]},
            "argument": {"type": "string", "maxLength": 320},
            "step": {"type": "integer"}},
            "required": ["action", "argument", "step"], "additionalProperties": False}
        retry = super().run(prompt, "Choose one next action from the current page and supplied evidence. "
                            "Return only the structured fields. argument is the literal button label, search text, "
                            "or one brief sentence for an internal action. For Backtrace give the target step "
                            "and a short reason. Use step 0 otherwise.", response_schema=schema)
        try:
            fields = json.loads(retry)
            name, argument = fields["action"], fields["argument"]
            if not isinstance(argument, str) or not argument.strip() or len(argument) > 320:
                return "Invalid compact action"
            if name == "Backtrace":
                if type(fields["step"]) is not int:
                    return "Invalid compact action"
                params = {"step_idx": fields["step"], "reason": argument}
            else:
                key = {"click": "button", "search": "product", "Think": "response",
                       "Store": "response", "Finish": "response"}[name]
                params = {key: argument}
        except (ValueError, KeyError, TypeError):
            return "Invalid compact action"
        return f"{name}[{json.dumps(params, ensure_ascii=False)}]"


def stored_page(turn, state, page):
    owner = state.get("asin") if state.get("page_type") in {"item", "item_sub"} else None
    source = f"Displayed page {owner or ''}\n{page}".strip()
    if owner and state.get("options"):
        source += "\nSelected options: " + json.dumps(state["options"], sort_keys=True, ensure_ascii=False)
    digest = sha256(source.encode()).hexdigest()
    return Evidence(f"turn-{turn+1}-page-{digest}", "tool", source, subject=owner)


def schema_action(actor, task, chain, entity_ids, *, revisit=False):
    operations = {"click": "button", "search": "product", "Store": "response",
                  "Finish": "response", "Backtrace": "step_idx"}
    prompt = actor.prompt_gen.action_prompt(task=task, actions=actor.actions, action_chain=chain)
    actor.logger.get_prompt(prompt)
    system = ("Choose a single action with the supplied JSON schema. When you have identified an entity "
              "to act on or inspect, use select_target and its exact observed ID. A missing fact and desired "
              "move are optional (use null). Otherwise explore with ordinary operations. Store records new "
              "evidence. Backtrace takes a decimal bookmark number. Finish ends this request.")
    if revisit:
        system += (" Before revisiting an entity, choose select_target with purpose inspect and name the "
                   "missing fact using its observed field label when available. Saved evidence answers the "
                   "lookup first. If you have enough evidence and intend to act, choose purpose commit, "
                   "missing null. Compare the available evidence against the request before choosing.")
    raw = actor.llm.run(prompt, system_prompt=system, response_schema=action_schema(entity_ids, operations, revisit=revisit))
    try:
        name, args = decode_action(json.loads(raw), entity_ids, operations, revisit=revisit)
        if name == "Backtrace":
            if not args.isascii() or not args.isdecimal():
                raise ValueError("Bookmark must be a decimal number")
            args = {"step_idx": int(args), "reason": "Revisit saved evidence"}
        elif name != "select_target":
            args = {operations[name]: args}
    except (ValueError, TypeError):
        return actor.__action_parser__("Invalid structured action")
    return actor.__action_parser__(f"{name}[{json.dumps(args, ensure_ascii=False)}]")


def comparison_progress(memory, turn, options):
    """Render the current request's progress exclusively from committed PCMS events."""
    prefix = f"turn-{turn+1}-page-"
    linked = set()
    lines = []
    for event in memory.events.values():
        if event.kind != "tool" or not event.id.startswith(prefix) or not event.subject:
            continue
        item = DecisionEvidence()
        item.observe({"page_type": "item", "asin": event.subject}, event.text)
        details = item.items.get(event.subject)
        if not details:
            continue
        note = memory.events.get(event.id + "-note")
        match = re.search(r"\boption\s*#?\s*(\d+)\b", note.text, re.I) if note else None
        label = "Unassigned"
        if match and 1 <= int(match[1]) <= len(options):
            number = int(match[1])
            linked.add(number)
            label = f"Option {number} (actor link)"
        lines.append(f"{label} | {event.subject} | {details['title']} | {details['price']} | {details['rating']}")
    missing = [n for n in range(1, len(options)+1) if n not in linked]
    if options:
        lines.append("Options without linked evidence: " + (", ".join(map(str, missing)) or "none"))
    return "\n".join(lines), missing


def capture_departure(memory, turn, step, state, page, thought, options):
    """Keep the observed object and the actor's provisional intention as separate PCMS events."""
    source = stored_page(turn, state, page)
    if source.id not in memory.events:
        memory.observe(source, verbatim=True)
        # A unique literal phrase in the request can link a search to its option.
        # An ambiguous search leaves the observation available without claiming a match.
        words = lambda text: re.findall(r"\w+", text.casefold())
        query = words(state.get("query_string") or "")
        matches = [i for i, option in enumerate(options, 1)
                   if len(query) >= 2 and f" {' '.join(query)} " in f" {' '.join(words(option))} "]
        if len(matches) == 1:
            memory.observe(Evidence(source.id + "-note", "action",
                                    f"Option {matches[0]} was the search target for this observed listing."), verbatim=True)
    if thought:
        prior = latest_intent(memory, turn)
        if thought != prior:
            memory.observe(Evidence(f"turn-{turn+1}-handoff-{step}", "action", thought), verbatim=True)
    return source.id


def latest_intent(memory, turn):
    prefix = f"turn-{turn+1}-handoff-"
    return next((e.text for e in reversed(memory.events.values()) if e.id.startswith(prefix)), "")


def keep_visible_candidate(memory, turn, step, options, state, page):
    option = option_for_search(options, state.get("query_string") or "")
    if option is None:
        return None
    if state.get("page_type") == "search":
        visible = set(state.get("asins", []))
        lines = [line.strip() for line in page.splitlines()]
        candidates = [(line[1:-1], title) for line, title in zip(lines, lines[1:])
                      if line.startswith("[") and line.endswith("]") and line[1:-1] in visible
                      and title and not title.startswith("[")]
    elif state.get("page_type") == "item" and state.get("asin"):
        evidence = DecisionEvidence()
        evidence.observe(state, page)
        candidates = [(key, record["title"]) for key, record in evidence.items.items()]
    else:
        return None
    observed = stored_page(turn, state, page)
    source = Evidence(observed.id.replace("-page-", "-candidate-source-", 1), "tool", observed.text,
                      subject=observed.subject)
    return retain_candidate(memory, turn, option, options[option-1], candidates, source, step)


def saved_result_ids(memory, turn):
    """Resolve visible search hits to the exact saved results page containing each title."""
    ids = {}
    for event in memory.events.values():
        if event.subject or event.kind != "tool" or not event.id.startswith(f"turn-{turn+1}-candidate-source-"):
            continue
        for key in re.findall(r"(?m)^\[([^\[\]\r\n]+)\][ \t]*\r?\n[^\[\s][^\n]*\n\s*\$", event.text):
            ids[key] = event.id
    return ids


class CycleRecovery:
    """Track repeated transitions since the last new observation within one request."""

    def __init__(self):
        self.pages = set()
        self.transitions = set()
        self.redirected = set()

    def returned(self, source, destination, observed_page):
        if observed_page not in self.pages:
            self.pages.add(observed_page)
            self.transitions.clear()
        if destination != "init":
            return False
        repeated = source in self.transitions
        self.transitions.add(source)
        return repeated

    def next_option(self, missing, previous_option):
        for number in missing:
            if number != previous_option and number not in self.redirected:
                self.redirected.add(number)
                return number
        return None


def fit_duplicate_feedback(context, feedback, count_tokens):
    lines = context.splitlines()
    while lines and count_tokens("\n".join([*lines, feedback])) > MEMORY_TOKENS:
        lines.pop()
    return "\n".join(lines)


def available_decision_action(command, candidate, allowed, state, page, bookmark_ids, conflicts):
    match = re.fullmatch(r"(click|search|backtrace)\[([^\[\]\r\n]+)\]", command, re.I)
    if not match:
        return None
    name, arg = match[1].lower(), match[2].strip()
    if not arg:
        return None
    if name == "backtrace" and arg in bookmark_ids:
        return {"name": "Backtrace", "params": {"step_idx": int(arg), "reason": "Revisit saved evidence"}}
    if name == "search" and "search[]" in allowed:
        return {"name": "search", "params": {"product": arg}}
    if name == "click" and f"click[{arg}]" in allowed and f"[{arg}]" in page:
        if arg.casefold() == "buy now" and (conflicts or state.get("asin") != candidate):
            return None
        return {"name": "click", "params": {"button": arg}}
    return None


def entity_move(command, target, allowed, state, page, bookmark_ids, conflicts):
    """Resolve a known destination. Never turn a navigation request into a purchase."""
    on_target = state.get("page_type") in {"item", "item_sub"} and state.get("asin") == target
    requested = available_decision_action(command, target, allowed, state, page, bookmark_ids, conflicts)
    if requested and requested["name"] == "Backtrace":
        if bookmark_ids[str(requested["params"]["step_idx"])] == target:
            return requested
    if requested and requested["name"] == "click" and on_target:
        button = requested["params"]["button"]
        if button not in {"Back to Search", "< Prev", "Next >"} or (button == "< Prev" and state.get("page_type") == "item_sub"):
            return requested
    if on_target:
        return None
    direct = available_decision_action(f"click[{target}]", target, allowed, state, page, bookmark_ids, conflicts)
    if direct:
        return direct
    for key, destination in bookmark_ids.items():
        if destination == target:
            return available_decision_action(f"Backtrace[{key}]", target, allowed, state, page, bookmark_ids, conflicts)
    return None


def remember_search(origins, memory, turn, state, page):
    """Index the first rendered result containing each ID and journal its exact query."""
    if state.get("page_type") != "search" or not state.get("query_string"):
        return
    visible = [key for key in state.get("asins", []) if f"[{key}]" in page and key not in origins]
    if not visible:
        return
    query, number = state["query_string"], state["page_num"]
    text = json.dumps({"query": query, "page": number, "visible_ids": visible}, ensure_ascii=False)
    key = f"turn-{turn+1}-search-origin-" + sha256(text.encode()).hexdigest()
    if key not in memory.events:
        memory.observe(Evidence(key, "tool", text), verbatim=True)
    origin = SearchOrigin(query, number, key)
    origins.update((key, origin) for key in visible)


def original_search_move(origin, target, state, page, allowed):
    """Follow a previously observed query using only operations offered on the live page."""
    def click(label):
        if f"click[{label}]" in allowed and f"[{label}]" in page:
            return {"name": "click", "params": {"button": label}}
    if state["page_type"] == "init":
        if "search[]" in allowed:
            return {"name": "search", "params": {"product": origin.query}}
        return None
    if state["page_type"] == "search" and state.get("query_string") == origin.query:
        if target in state.get("asins", []):
            return click(target)
        if state["page_num"] < origin.page_number:
            return click("Next >")
        if state["page_num"] == origin.page_number:
            return None
    return click("Back to Search")


def product_loop(actor, task, page, memory, trace, directory, turn, backtraces_left, *,
                 global_rules="", saved_actions=(), prior_context=None, retry_action=None, retain_matches=False,
                 compare_on_repeat=False, carry_decision=False, execute_decision=False, retain_target=False,
                 select_target=False, check_revisit=False, retrace_search=False, decision_table=False,
                 replay_initial_search=False):
    """Only the live page, immediate action and retrieved PCMS records reach the policy."""
    env, session = actor.webshop_env, actor.session_id
    bookmarks = {0: (copy.deepcopy(env.sessions[session]), page)}
    stored_steps = {}
    visited = set()
    search_destinations = {}
    origins = {}
    lookup = None
    recovery = CycleRecovery()
    cycle_source = None
    duplicate_store = False
    decision = None
    pending = None
    feedback_sources = {}
    last = []
    refresh = True
    query = task.instruction
    # Prior-product evidence is fixed while this product is open. Current-product
    # Store and navigation events remain immediately visible through the journal.
    prior = prior_context if prior_context is not None else memory.recall(query, token_limit=MEMORY_TOKENS)
    receipts = [event for event in memory.events.values() if event.kind == "tool" and event.id.endswith("-receipt")]
    checks = CheckoutConstraints(global_rules, actor.goal_dict.get("avoid_notes"), receipts)
    table_policy = None
    trace.emit("memory", "Checkout constraints from request and receipts", turn=turn,
               budget_clause=checks.budget_quote, price_sources=list(checks.prices), exclusions=checks.exclusions)
    receipt_context = ""
    for event in reversed(receipts):
        candidate = f"[{event.id}] {event.text}\n" + receipt_context
        if memory.count_tokens(candidate) <= MEMORY_TOKENS // 2:
            receipt_context = candidate
    for step in range(1, MAX_STEPS + 1):
        replaying = step <= len(saved_actions)
        if not replaying:
            write_json(directory / "progress.json", {"product": turn + 1, "step": step})
            if retain_matches:
                updated = keep_visible_candidate(memory, turn, step, actor.goal_dict["available_options"],
                                                 env.sessions[session], page)
                if updated:
                    trace.emit("memory", "Retained option candidate", turn=turn, step=step, representative=updated)
                    refresh = True
        if refresh:
            options = actor.goal_dict["available_options"]
            progress, missing = comparison_progress(memory, turn, options)
            intent = latest_intent(memory, turn)
            if intent:
                # Decisions are frequently at the end of a reasoning action. Preserve
                # its exact suffix, including the full note whenever it fits.
                intent_words = intent.split()
                while intent_words and memory.count_tokens(" ".join(intent_words)) > MEMORY_TOKENS // 5:
                    intent_words = intent_words[1:]
                if intent_words:
                    progress = "Earlier actor intention (revisable): " + " ".join(intent_words) + "\n" + progress
            if retain_matches:
                lines = [f"Option {i} leading literal match {r['candidate']}: {r['title']}. "
                         f"Unconfirmed terms: {', '.join(r['missing']) or 'none'}."
                         for i, r in sorted(representatives(memory, turn).items())]
                progress = "\n".join([*lines, progress])
            progress_lines = []
            for line in progress.splitlines():
                proposed = "\n".join([*progress_lines, line])
                if (memory.count_tokens(proposed) <= MEMORY_TOKENS // 2 and
                        memory.count_tokens(receipt_context + proposed) <= MEMORY_TOKENS):
                    progress_lines.append(line)
            progress = "\n".join(progress_lines)
            context = "\n".join(part for part in (receipt_context.rstrip(), progress) if part)
            delivered = []
            # Verbatim source records can contain line breaks. Pack whole records.
            for record_id, record in zip(prior["delivered_ids"], prior.get("source_lines", []), strict=True):
                candidate = "\n".join(part for part in (context, record) if part)
                if memory.count_tokens(candidate) <= MEMORY_TOKENS:
                    context = candidate
                    delivered.append(record_id)
            if not replaying:
                trace.emit("retrieval", "PCMS context delivered to shopping actor", turn=turn, step=step,
                           context=context, progress=progress, records=delivered)
            refresh = False
        current_context = context
        current = env.sessions[session]
        source = stored_page(turn, current, page)
        if retrace_search:
            remember_search(origins, memory, turn, current, page)
        if check_revisit and source.subject:
            visited.add(source.subject)
            route_query = normalized(current.get("query_string") or "")
            if route_query:
                search_destinations.setdefault(route_query, set()).add(source.subject)
            details = DecisionEvidence()
            details.observe(current, page)
            title = details.items.get(source.subject, {}).get("title")
            for alias in (source.subject, title):
                if alias:
                    search_destinations.setdefault(normalized(alias), set()).add(source.subject)
        conflicts = checks.check(current, page)
        bookmark_ids = {}
        bookmark_text = ""
        if execute_decision and backtraces_left:
            for idx, (saved_state, saved_page) in bookmarks.items():
                if saved_state.get("page_type") == "item" and saved_page != page:
                    line = f"Backtrace[{idx}] = {saved_state['asin']}"
                    proposed = "\n".join(filter(None, (bookmark_text, line)))
                    if memory.count_tokens(proposed) <= MEMORY_TOKENS // 8:
                        bookmark_text = proposed
                        bookmark_ids[str(idx)] = saved_state["asin"]
        if compare_on_repeat and duplicate_store and last:
            current_context = fit_duplicate_feedback(context, last[0][1], memory.count_tokens)
        if carry_decision:
            feedback = last[0][1] if duplicate_store and last else ""
            if bookmark_text:
                reserve = "\n".join(filter(None, (bookmark_text, feedback)))
                current_context = fit_duplicate_feedback(current_context, reserve, memory.count_tokens)
            current_context = decision_context(current_context, decision, "\n".join(filter(None,(bookmark_text, feedback))),
                                               memory.count_tokens, MEMORY_TOKENS)
            if bookmark_text:
                current_context = "\n".join(filter(None, (current_context, bookmark_text)))
        if check_revisit and last and last[0][1].startswith(("Saved fact:", "Inspected ")):
            current_context = fit_duplicate_feedback(current_context, last[0][1], memory.count_tokens)
        chain = [(None, "PCMS evidence and progress:\n" + current_context)] if current_context else []
        chain.append((None, "Emit exactly one action and end the response. Keep Think and Store concise. "
                      "Store new evidence once, naming the option number in the note when applicable. "
                      "Use saved evidence for comparisons. Investigate missing alternatives, then act on the decision."))
        chain.extend(last)
        if carry_decision and not retain_target:
            chain.append((None, THINK_FORMAT))
        if select_target:
            chain.append((None, "Use select_target to choose the observed entity for your next action. "
                          "Its own source is linked automatically. For a lookup, name the specific missing fact. "
                          "For navigation the adapter can use an observed link or bookmark. Checkout requires "
                          "an explicit click[Buy Now] on the selected listing. Earlier outcomes stay as recorded."))
            if retrace_search:
                chain.append((None, "For a missing field, select the exact entity with purpose inspect. "
                              "If necessary, the adapter can repeat its observed search, verify its ID, "
                              "and return the field from the opened page. Each navigation uses an action."))
        elif retain_target:
            chain.append((None, 'When choosing an entity to inspect or commit to, use Think[{"target":"observed ID",'
                          '"evidence":["observed ID"],"missing":"specific fact or none","move":"one available operation"}]. '
                          'For a lookup use the exact entity whose fact you need. Use click[visible button] or Backtrace[step]. '
                          'The target survives a bad move. A visible link or saved bookmark for that same entity can take you '
                          'there on the next step. Make a new explicit decision to change target. Unknown prior outcomes stay unknown.'))
        elif execute_decision:
            chain.append((None, "In Think's fourth field give exactly one executable action: click[visible button], "
                          "search[keywords] from search entry, or Backtrace[step] from the listed bookmarks. "
                          "Choose a move toward the candidate or the missing fact. Buy Now requires the chosen "
                          "candidate's own open page. The next step executes the move if it is still available."))
        if retain_matches:
            chain.append((None, "Keep the best-supported identity for each requested alternative across pages. "
                          "The leading literal match is provisional. Compare its distinguishing attributes "
                          "against the current evidence before replacing it. Verify identity before ranking "
                          "the alternatives by the requested preference and committing."))
        chain.append((None, f"Current page (step {step}, {MAX_STEPS-step+1} actions left):\n{page}"))
        allowed = env.get_action_space(session) if execute_decision else ()
        def bind(command, candidate):
            if retain_target:
                return entity_move(command, candidate, allowed, current, page, bookmark_ids, conflicts)
            return available_decision_action(command, candidate, allowed, current, page, bookmark_ids, conflicts)
        planned = None
        if decision_table and not replaying and options:
            if table_policy is None:
                table_policy = TablePolicy(actor, task.instruction, memory, turn, checks, trace, MEMORY_TOKENS)
                if saved_actions:
                    table_policy.restore(step)
                if replay_initial_search:
                    if (len(saved_actions) != 1 or current["page_type"] != "search"
                            or saved_actions[0]["params"]["product"] != options[0]):
                        raise ValueError("The restored search does not match the first option")
                    table_policy.query_index = 1
            planned = table_policy.next_move(step, current, page, source, allowed, origins,
                                             receipt_context, bind, original_search_move)
            if planned:
                decision = pending = lookup = None
                trace.emit("action", "Decision table operation", turn=turn, step=step,
                           target=table_policy.commitment, binding=planned)
            else:
                if current_context:
                    chain.pop(0)
                current_context = table_policy.context(receipt_context)
                chain.insert(0, (None, current_context))
        queued = None
        if pending:
            if (pending["on_observation"] == source.id and
                    pending["tool_evidence_count"] == sum(e.kind == "tool" for e in memory.events.values()) and
                    bind(pending["next_action"], pending["candidate"]) == pending["executable"]):
                queued = pending["executable"]
            pending = None
        route_action = None
        if lookup and queued is None and not replaying:
            route_action = original_search_move(lookup["origin"], lookup["target"], current, page, allowed)
            if not route_action:
                message = f"Original search could not locate {lookup['target']} on the recorded results page."
                trace.emit("action", "Original search route unavailable", turn=turn, step=step, target=lookup["target"])
                chain.append((None, message))
                decision = lookup = None
        already_saved = source.id in stored_steps
        if conflicts:
            chain.append((None, "Checkout blocked on this listing. " + " ".join(conflicts)))
        if already_saved:
            chain.append((None, f"This page is saved at step {stored_steps[source.id]}. Use the existing evidence."))
        redirect = None
        if cycle_source:
            note = memory.events.get(cycle_source + "-note")
            match = re.search(r"\boption\s*#?\s*(\d+)\b", note.text, re.I) if note else None
            previous_option = int(match[1]) if match else None
            redirect = recovery.next_option(missing, previous_option)
            if not replaying:
                trace.emit("action", "Repeated route without new evidence", turn=turn, step=step,
                           source=cycle_source, unresolved=missing, next_option=redirect)
            chain.append((None, "This route has already returned to search without new evidence. "
                          "Use the comparison above and choose a different route, or complete the decision."))
            cycle_source = None
        if duplicate_store:
            chain.append((None, "This write already succeeded. Choose the next unresolved comparison "
                          "or execute the decision supported by the saved evidence."))
            duplicate_store = False
        if replaying:
            from agentcore.commons import AgentAct
            saved = saved_actions[step-1]
            action = AgentAct(name=saved["action"], params=saved["params"], valid=saved["valid"])
        elif retry_action is not None:
            action = actor.__action_parser__(retry_action)
            if not action.valid or action.name.lower() != "search":
                raise ValueError("The saved transport retry is not a valid search")
            trace.emit("action", "Retried recorded search with repaired routing", turn=turn, step=step)
            retry_action = None
        elif planned:
            action = actor.__action_parser__(f"{planned['name']}[{json.dumps(planned['params'], ensure_ascii=False)}]")
        elif queued is not None:
            action = actor.__action_parser__(f"{queued['name']}[{json.dumps(queued['params'], ensure_ascii=False)}]")
            trace.emit("action", "Executed saved next action", turn=turn, step=step, binding=queued)
        elif route_action:
            action = actor.__action_parser__(f"{route_action['name']}[{json.dumps(route_action['params'], ensure_ascii=False)}]")
            trace.emit("action", "Followed original search", turn=turn, step=step, target=lookup["target"],
                       query=lookup["origin"].query, source=lookup["origin"].source, binding=route_action)
        elif redirect is None and select_target:
            known = set(saved_result_ids(memory, turn))
            if retrace_search:
                known.update(origins)
            known.update(e.subject for e in memory.events.values() if e.kind == "tool" and e.subject
                         and e.id.startswith(f"turn-{turn+1}-"))
            if source.subject:
                known.add(source.subject)
            visible = current.get("asins", []) if current.get("page_type") == "search" else []
            known.update(key for key in visible if f"[{key}]" in page)
            shown = "\n".join([current_context, page, last[0][1] if last else "", source.subject or ""])
            entity_ids = sorted(key for key in known if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", shown))
            action = schema_action(actor, task, chain, entity_ids, revisit=check_revisit)
        elif redirect is None:
            action = actor.__next_act__(task, chain)
        else:
            # One ordinary, counted search, using a user-supplied alternative verbatim.
            params = {"product": options[redirect - 1]}
            action = actor.__action_parser__(f"search[{json.dumps(params, ensure_ascii=False)}]")
        name = action.name.lower() if action.valid else ""
        params = action.params or {}
        if not replaying:
            trace.before("Execute WebShop action", category="tool", turn=turn)
        before_state = dict(env.sessions[session])
        before_page = page
        protected_move = retain_target and decision and name in {"click", "search", "backtrace"} and not replaying and not route_action
        target = decision["candidate"] if decision else None
        revisit_feedback = ""
        if check_revisit and not replaying and not planned:
            destination = None
            if name == "click" and params.get("button") in visited:
                destination = params["button"]
            elif name == "backtrace":
                bookmark = bookmarks.get(params.get("step_idx"))
                destination = bookmark[0].get("asin") if bookmark else None
            elif name == "search":
                previous = search_destinations.get(normalized(params.get("product", "")), set())
                if len(previous) == 1:
                    destination = next(iter(previous))
            if destination and destination in visited and not route_action and not (decision and decision["candidate"] == destination):
                revisit_feedback = f"Revisit check: select {destination} and name the missing fact, or commit if the evidence is sufficient."
            if name == "select_target" and params.get("purpose") == "inspect":
                scoped = (e for e in memory.events.values() if e.id.startswith(f"turn-{turn+1}-"))
                fact = saved_fact(scoped, params["target"], params["missing"])
                if fact and memory.count_tokens(f"{params['target']} {params['missing']} {fact[0]} {fact[1]}") <= MEMORY_TOKENS // 4:
                    revisit_feedback = f"Saved fact: {params['target']} | {params['missing']}: {fact[0]} [source: {fact[1]}]. Use this evidence in your decision."
                    decision = pending = None
                trace.emit("retrieval", "Revisit fact lookup", turn=turn, step=step, target=params["target"],
                           field=params["missing"], served=bool(revisit_feedback), source=fact[1] if fact else None)
            if revisit_feedback and name != "select_target":
                trace.emit("action", "Revisit needs a named fact", turn=turn, step=step, destination=destination)
        if check_revisit and replaying and saved["observation"].startswith(("Revisit check:", "Saved fact:")):
            revisit_feedback = saved["observation"]
            if revisit_feedback.startswith("Saved fact:"):
                decision = pending = None
        if protected_move and not revisit_feedback:
            arg = params.get({"click":"button","search":"product","backtrace":"step_idx"}[name])
            verified = bind(f"{name}[{arg}]", target)
            if verified and (verified["name"].lower() != name or
                             str(verified["params"].get({"click":"button","search":"product","backtrace":"step_idx"}[name])) != str(arg)):
                trace.emit("action", "Rerouted move to retained entity", turn=turn, step=step, target=target,
                           requested={"name": name, "params": params}, executed=verified)
                action = actor.__action_parser__(f"{verified['name']}[{json.dumps(verified['params'], ensure_ascii=False)}]")
                name, params = action.name.lower(), action.params
            protected_move = verified is None
        if revisit_feedback:
            observation = revisit_feedback
        elif protected_move:
            observation = f"Target {target} retained. Choose a move for that entity or explicitly select a new target."
        elif table_policy and name == "click" and str(params.get("button", "")).strip().casefold() == "buy now" and (
                not table_policy.commitment or source.subject != table_policy.commitment or
                source.subject not in table_policy.table.leaders()):
            observation = "Checkout needs a verified eligible winner and an explicit execution decision."
        elif name == "click" and str(params.get("button", "")).strip().casefold() == "buy now" and conflicts:
            observation = "Checkout blocked. " + " ".join(conflicts)
            trace.emit("action", "Blocked conflicting checkout", turn=turn, step=step, source=source.id, conflicts=conflicts)
        elif carry_decision and (name == "think" or (select_target and name == "select_target")):
            if replaying:
                event = memory.events.get(f"turn-{turn+1}-decision-{step}")
                if event:
                    decision = json.loads(event.text)
                    pending = decision if execute_decision and "executable" in decision else None
                observation = saved["observation"]
            else:
                response = params if retain_target and "target" in params else params.get("response")
                if check_revisit and params.get("purpose") == "inspect" and str(params.get("move")).strip().casefold() == "click[buy now]":
                    response = dict(params, move=None)
                observed = saved_result_ids(memory, turn)
                if retrace_search:
                    observed.update((key, info.source) for key, info in origins.items())
                if name == "select_target" and current.get("page_type") == "search" and params["target"] in current.get("asins", []) and f"[{params['target']}]" in page:
                    if source.id not in memory.events:
                        memory.observe(source, verbatim=True)
                    observed[params["target"]] = source.id
                proposal = save_decision(memory, turn, step, response, source,
                                         candidates=representatives(memory, turn),
                                         observed_ids=observed,
                                         citations=feedback_sources if last and last[0][0].name.lower()=="store" else {},
                                         resolve_action=bind if execute_decision else None, retain_target=retain_target)
                if proposal:
                    decision = proposal
                    pending = proposal if "executable" in proposal else None
                    trace.emit("memory", "Saved revisable decision", turn=turn, step=step, record=decision)
                observation = ("Decision saved." if proposal else
                               "Decision not saved. Use four fields and cite only observed IDs, or take an action.")
                if retain_target:
                    observation = (f"Target {proposal['candidate']} saved. "
                                   + ("Move queued." if pending else "Move unavailable; choose a legal route.")
                                   if proposal else "Decision needs a known target and observed sources; previous target retained.")
            if retrace_search and decision and name == "select_target" and params.get("purpose") == "inspect" and params["target"] in origins:
                lookup = {"target": params["target"], "field": params["missing"], "origin": origins[params["target"]]}
                if not replaying and not pending:
                    observation = f"Inspecting {lookup['target']} using its original search."
        elif name == "store":
            feedback_sources = {}
            note = params.get("response")
            if isinstance(note, str) and note.strip():
                # The note is an assertion. Give PCMS the actual source separately so
                # its confirmed-evidence reader can retrieve observations from this page.
                source = stored_page(turn, env.sessions[session], page)
                if source.id in stored_steps:
                    duplicate_store = True
                    observation = f"PCMS already holds this page at Step {stored_steps[source.id]}. Use the saved evidence."
                    if compare_on_repeat and replaying:
                        observation = saved["observation"]
                        if carry_decision and step == len(saved_actions):
                            field = actor.goal_dict["preference"].rsplit("-", 1)[-1]
                            _, refs = saved_comparison(memory, turn, options, field, MEMORY_TOKENS // 2)
                            feedback_sources = {k:v for k,v in refs.items() if f"[{k}]" in observation}
                    elif compare_on_repeat:
                        field = actor.goal_dict["preference"].rsplit("-", 1)[-1]
                        comparison, sources = saved_comparison(memory, turn, options, field, MEMORY_TOKENS // 2)
                        feedback_sources = sources
                        observation += "\n" + comparison
                        trace.emit("retrieval", "Comparison returned on duplicate Store", turn=turn, step=step,
                                   feedback=observation, sources=sources)
                    if not replaying:
                        trace.emit("memory", "Reused stored page without model calls", turn=turn, step=step, source=source.id)
                else:
                    if replaying:
                        if source.id not in memory.events:
                            raise ValueError("Recorded Store is missing its saved source")
                    else:
                        memory.observe(source, verbatim=True)
                        memory.observe(Evidence(source.id + "-note", "action", note), verbatim=True)
                    stored_steps[source.id] = step
                    recovery.transitions.clear()
                    bookmarks[step] = (copy.deepcopy(env.sessions[session]), page)
                    observation = f"Information stored in PCMS. Current page bookmark: Step {step}."
                    refresh = True
            else:
                observation = "Store requires a nonempty response."
        elif name == "backtrace":
            bookmark = str(params.get("step_idx", ""))
            if backtraces_left and bookmark.isdecimal() and int(bookmark) in bookmarks:
                state, page = bookmarks[int(bookmark)]
                env.sessions[session] = copy.deepcopy(state)
                env.obs = page
                observation = f"Returned to open product bookmark {bookmark}."
                backtraces_left -= 1
            else:
                observation = "Use an available Store bookmark on this open product or navigate the current page."
        else:
            if replaying and (name == "finish" or str(params.get("button", "")).casefold() == "buy now"):
                raise ValueError("Refusing to replay a terminal action")
            observation = actor.forward(task, action)
            if name in {"search", "click"} and env.get_obs():
                page = env.get_obs()
        after = env.sessions[session]
        if lookup and after.get("page_type") == "item" and after.get("asin") == lookup["target"]:
            opened = stored_page(turn, after, page)
            if opened.id not in memory.events:
                memory.observe(opened, verbatim=True)
            result = saved_fact([opened], lookup["target"], lookup["field"])
            value = result[0] if result else None
            rendered = value if value is not None else "not displayed"
            if memory.count_tokens(rendered) > MEMORY_TOKENS // 4:
                rendered = "value exceeds the feedback budget; see the linked source"
            observation = (f"Inspected {lookup['target']} | {lookup['field']}: "
                           f"{rendered} [source: {opened.id}].")
            if not replaying:
                trace.emit("retrieval", "Verified entity field", turn=turn, step=step, target=lookup["target"],
                           arrived_entity=after["asin"], field=lookup["field"], value=value, source=opened.id,
                           origin=lookup["origin"].source)
            lookup = pending = None
        elif lookup and (route_action or queued) and not replaying and (
                before_state == after or (after.get("page_type") == "item" and after.get("asin") != lookup["target"])):
            observation = f"Could not verify {lookup['target']}; the requested field remains unknown."
            trace.emit("action", "Original search transition failed", turn=turn, step=step, target=lookup["target"])
            lookup = pending = decision = None
        if retain_target and decision and name in {"click","backtrace","search"} and not replaying:
            trace.emit("action", "Target navigation outcome", turn=turn, step=step, target=target,
                       from_entity=before_state.get("asin"), from_page=before_state.get("page_type"),
                       page_type=after.get("page_type"), arrived_entity=after.get("asin"), action=name, params=params,
                       reached=not protected_move and before_state != after and
                               after.get("page_type") in {"item","item_sub","end"} and after.get("asin")==target,
                       rejected=bool(protected_move or revisit_feedback))
        if retrace_search and observation.startswith("Inspected "):
            decision = None
        if (before_state.get("page_type") == "item" and before_state.get("asin")
                and after.get("page_type") != "end" and
                (after.get("page_type"), after.get("asin")) != ("item", before_state["asin"])):
            thought = ""
            if not carry_decision and last and last[0][0].name.lower() == "think":
                thought = (last[0][0].params or {}).get("response") or ""
            source_id = (stored_page(turn, before_state, before_page).id if replaying else
                         capture_departure(memory, turn, step, before_state, before_page, thought, options))
            if source_id not in stored_steps:
                stored_steps[source_id] = step
                recovery.transitions.clear()
                bookmarks[step] = (copy.deepcopy(before_state), before_page)
            if not replaying:
                trace.emit("memory", "Saved evidence on page departure", turn=turn, step=step,
                           source=source_id, has_intent=bool(thought))
            refresh = True
        if name in {"search", "click", "backtrace"} and page != before_page:
            destination = after.get("page_type")
            arrived = stored_page(turn, after, page).id
            if recovery.returned(source.id, destination, arrived):
                cycle_source = source.id
        if replaying:
            if observation != saved["observation"]:
                raise ValueError(f"Storefront replay diverged at step {step}")
            if step == len(saved_actions):
                refresh = True
                trace.emit("run", "Restored open product actions without model calls", turn=turn, through_step=step)
        else:
            trace.emit("action", "WebShop action", turn=turn, step=step-1, action=action.name,
                       params=params, valid=action.valid, observation=observation)
        if env.sessions[session]["page_type"] == "end" or task.completion == "completed":
            actor.checkout_page = before_page
            break
        last = [(action, observation if name not in {"search", "click"} or observation != page else "Page displayed.")]
    return step, backtraces_left


def run_actor(args, row, url, storefront, webshop, score_bundle, *,
              cohort_manifest=None, cohort_trace=None, checkpoint=None, stop_on_miss=False):
    # Imports resolve against the verified author checkout configured by the pilot.
    from shop_mage_agent import BundleSharedState, ShoppingMAGEAgent
    from .run_webshop_mage import IrreversibleCheckout

    class Actor(IrreversibleCheckout, ShoppingMAGEAgent):
        pass

    load_env(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/travel.yaml").read_text())
    settings = cfg["agent"]
    bundle = row["id"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    directory = out / f"bundle-{bundle}"
    single_resume = args.resume and cohort_manifest is None
    directory.mkdir(exist_ok=single_resume or checkpoint is not None)
    if args.lab_control and not args.lab_control.exists():
        args.lab_control.parent.mkdir(exist_ok=True, parents=True)
        write_json(args.lab_control, {"mode": "run", "revision": 0})
    trace = BundleTrace(cohort_trace or LabTrace(out, args.lab_control), bundle, directory)
    if checkpoint is not None:
        trace.memory_trace.resume()
    manifest = dict(status="running", kind="webshop", case="MAGE-inspired actor with PCMS only",
                    actor="upstream-policy-pcms-cycle-recovery", model=settings["model"], route=settings["routing"],
                    pcms_read_mode="jev-gap-fill", jev_model=JEV_MODEL, memory_tokens=MEMORY_TOKENS,
                    actor_thinking=False, max_steps=MAX_STEPS, selection_seed=PILOT_SEED,
                    author_commit=MAGE_COMMIT, dataset_sha256=SHOPPING_SHA256, catalog_revision=CATALOG_REVISION,
                    bundles=[bundle], products_per_bundle=len(row["questions"]), checkout="irreversible",
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    checkout_source_sha256=sha256(Path(__file__).with_name("webshop_checkout.py").read_bytes()).hexdigest(),
                    actor_stop=["\nObservation:"], actor_output_limit=512, historical_reads="product-entry",
                    journal="verbatim pages and provisional notes",
                    hypothesis="Two timeouts repeated search routes. Allow normal actions on saved pages and redirect a repeated return to search with no new evidence to an unresolved request alternative. Keep checkout constraints fixed.",
                    expected_results="At least 4/6 correct at no more than RUB 66.87167812. Recover product 2, inspect multiple distinct alternatives on product 4 before the step limit, and verify in the trace that a detected cycle leads to a different search. Report elapsed time and timeouts.")
    outcomes = list(checkpoint["outcomes"]) if checkpoint else []
    retain_matches = getattr(args, "retain_candidates", False)
    compare_on_repeat = getattr(args, "compare_on_repeat", False)
    carry_decision = getattr(args, "carry_decision", False)
    execute_decision = getattr(args, "execute_decision", False)
    retain_target = getattr(args, "retain_target", False)
    select_target = getattr(args, "select_target", False)
    check_revisit = getattr(args, "check_revisit", False)
    retrace_search = getattr(args, "retrace_search", False)
    decision_table = getattr(args, "decision_table", False)
    if retain_matches:
        manifest.update(actor="upstream-policy-pcms-retained-candidates",
                        candidate_source_sha256=sha256(Path(__file__).with_name("candidate_evidence.py").read_bytes()).hexdigest(),
                        hypothesis="A page change displaced a better-supported match. Retain one source-linked representative per requested alternative before comparing preferences.",
                        expected_results="The saved product 1 replay retains the first gel representative through checkout. In a fresh run product 1 must be correct; measure whether product 2 also improves and report six-product accuracy, cost and time versus existing irreversible MAGE.")
    if compare_on_repeat:
        manifest.update(actor="upstream-policy-pcms-duplicate-comparison",
                        hypothesis="Return already observed comparison values when a repeated Store would otherwise only acknowledge the write.",
                        expected_results="Preserve the first two purchases, recover product 3, at least 4/6 correct and at most 27 duplicate Stores.")
    if carry_decision:
        manifest.update(actor="upstream-policy-pcms-decision-record",
                        decision_source_sha256=sha256(Path(__file__).with_name("decision_record.py").read_bytes()).hexdigest(),
                        hypothesis="A bounded, source-linked Think record keeps the intended action available after navigation.",
                        expected_results="Preserve products 1–4, achieve at least 5/6 correct and zero no-purchase timeouts. Compare cost and duration with the duplicate-Store feedback run.")
    if execute_decision:
        manifest.update(actor="upstream-policy-pcms-executable-decision",
                        hypothesis="Binding the next operation to observed evidence prevents the actor from abandoning a supported decision before it acts.",
                        expected_results="Pass both navigation replays, preserve products 1–4, achieve at least 5/6 correct and zero no-purchase timeouts within the existing limits.")
    if retain_target:
        manifest.update(actor="upstream-policy-pcms-target-bound",
                        hypothesis="A grounded target survives an invalid move. The adapter can bind a verified route to the same entity.",
                        expected_results="Pass both replay gates on actual navigation; preserve products 1–4, achieve at least 5/6 correct and zero no-purchase timeouts.")
    if select_target:
        manifest.update(actor="upstream-policy-pcms-schema-target",
                        schema_source_sha256=sha256(Path(__file__).with_name("target_action.py").read_bytes()).hexdigest(),
                        hypothesis="A schema-constrained choice makes an intended entity available to the next action.",
                        expected_results="Reach each correct listing in the two replays. In a fresh run preserve products 1–4, achieve at least 5/6 correct and zero timeouts.")
    if check_revisit:
        manifest.update(actor="upstream-policy-pcms-revisit-fact",
                        revisit_source_sha256=sha256(Path(__file__).with_name("revisit.py").read_bytes()).hexdigest(),
                        hypothesis="Resolving a named missing fact from saved observations reduces unnecessary revisits.",
                        expected_results="Reach both correct replay listings. In the conditional fresh run preserve products 1–4, achieve at least 5/6 correct and zero purchase timeouts.")
    if retrace_search:
        manifest.update(actor="upstream-policy-pcms-original-search",
                        hypothesis="An observed query and exact entity ID let an inspection recover a missing field.",
                        expected_results="Both correct replay listings reached within the frozen deadlines. In the conditional fresh run preserve products 1–4, achieve at least 5/6 correct and zero timeouts.")
    if decision_table:
        manifest.update(actor="pcms-eligibility-table",
                        table_sources={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                       for name in ("decision_table.py", "webshop_table.py")},
                        hypothesis="Source-linked eligibility checks before ranking and explicit execution should prevent repeated inspections and abandoned purchases.",
                        expected_results="Correct first purchases for both linked checkpoints, then 6/6 from scratch, no timeouts, at most RUB 40 and 30 minutes.")
    if stop_on_miss:
        manifest.update(case="Linked diagnostic replay", restored_products=len(outcomes))
    remaining = checkpoint["backtraces_left"] if checkpoint else 5
    prior_elapsed = 0
    if single_resume:
        previous = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        for key in ("actor", "model", "route", "bundles", "dataset_sha256", "checkout", "max_steps", "memory_tokens", "checkout_source_sha256"):
            if previous.get(key) != manifest[key]:
                raise ValueError(f"Recovery configuration differs: {key}")
        if previous["status"] not in {"failed", "stopped"}:
            raise ValueError("Recovery requires an exited worker")
        outcomes = json.loads((directory / "purchase_results.json").read_text(encoding="utf-8"))
        if [r["product"] for r in outcomes] != list(range(1, len(outcomes)+1)) or not 0 < len(outcomes) < len(row["questions"]):
            raise ValueError("Expected a contiguous prefix of scored products")
        trace.trace.resume()
        trace.memory_trace.resume()
        scored = []
        with trace.trace.timeline.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                data = event["data"]
                if event["title"] == "Product session started" and data["turn"] >= len(outcomes):
                    raise ValueError("An open product needs action replay before it can resume")
                if event["title"] == "Product scored":
                    scored.append({key: data[key] for key in ("product", "purchase", "passed", "steps")})
                if event["title"] == "WebShop action" and str(data["observation"]).startswith("Returned to open product bookmark"):
                    remaining -= 1
        if scored != outcomes:
            raise ValueError("Purchase checkpoint differs from the score trace")
        prior_elapsed = previous["elapsed_seconds"]
        manifest.update(resumed_after_product=len(outcomes), previous_source_sha256=previous["source_sha256"],
                        previous_error=previous.get("error"))
        trace.emit("run", "Resumed from scored purchases", completed=len(outcomes))
    if cohort_manifest is None:
        write_json(out / "manifest.json", manifest)
        write_json(out / "setup.json", {"status": "ready", "message": "Catalog verified. Running the matched purchases."})
    else:
        manifest = cohort_manifest
    tokenizer = Tokenizer.from_file(str(verify_tokenizer(ROOT)[0]))
    env = webshop(url)
    suffix = uuid4().hex[:8]
    start = monotonic()
    try:
        with LabPolzaClient(trace=trace, model=settings["model"], base_url=settings["base_url"],
                provider=settings["routing"], seed=cfg["experiment"]["seed"], temperature=settings["temperature"],
                max_tokens=settings["max_completion_tokens"], extraction_max_tokens=2048,
                extraction_reasoning=settings["extraction_reasoning"], stream=settings["stream"], retries=2,
                transient_retries=3, persistent_backoff=True, timeout=settings["request_timeout_seconds"],
                max_total_tokens=math.inf, max_cost_rub=None, usage_path=out / "usage.jsonl") as client:
            llm = BoundedShoppingPolicy(client, directory, f"pcms-{bundle}", actor_thinking=False,
                                        action_stop=manifest["actor_stop"], action_max_tokens=manifest["actor_output_limit"])

            def complete(operation, system, data, schema):
                return polza_json(client, directory, f"bundle-{bundle}", operation, system, data, schema)

            memory = BlackBoxMemory(directory / "pcms_memory.jsonl", complete,
                                    lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids),
                                    trace, read_mode="jev-gap-fill", judge=JevRelevance(client, trace, cache=True))
            if outcomes:
                llm.turn = len(outcomes)-1
                save_purchase_evidence(memory, bundle, llm.turn, row["questions"][llm.turn], outcomes[-1]["purchase"])
            for turn, question in enumerate(row["questions"]):
                if turn < len(outcomes):
                    continue
                llm.turn = turn
                session = f"bundle_{bundle}_{turn}_w{suffix}"
                page, *_ = env.step(session, "reset[]")
                preamble, goal = re.split(r"-{32,}", question, maxsplit=1)
                role, constraint = preamble.split("*** GLOBAL RULES ***", 1)
                actor = Actor(role.strip(), constraint.strip(), goal.strip(), session, turn, BundleSharedState(),
                              env, llm, max_steps=MAX_STEPS, log_file=str(directory / f"actor-{turn+1}.log"))
                task = actor.build_task()
                resuming_product = checkpoint is not None and turn == checkpoint["turn"]
                trace.emit("run", "Product session restored" if resuming_product else "Product session started",
                           condition="pcms", turn=turn, query=question)
                replay = checkpoint["replay"] if resuming_product else {}
                steps, remaining = product_loop(actor, task, page, memory, trace, directory, turn, remaining,
                                                global_rules=constraint, retain_matches=retain_matches,
                                                compare_on_repeat=compare_on_repeat, carry_decision=carry_decision,
                                                execute_decision=execute_decision, retain_target=retain_target,
                                                select_target=select_target, check_revisit=check_revisit,
                                                retrace_search=retrace_search, decision_table=decision_table, **replay)
                state = env.sessions[session]
                purchase = None
                if state["page_type"] == "end":
                    if storefront is not None:
                        product = storefront.product_item_dict[state["asin"]]
                        title, price = product["Title"], product["Price"]
                    else:
                        observed = DecisionEvidence()
                        observed.observe({"page_type": "item", "asin": state["asin"]}, actor.checkout_page)
                        product = observed.items[state["asin"]]
                        title, price = product["title"], product["price"].removeprefix("Price:").strip()
                    purchase = dict(asin=state["asin"], title=title, price=price, options=state.get("options", {}))
                passed = purchase is not None and state["reward"] >= 1
                outcome = dict(product=turn+1, purchase=purchase, passed=passed, steps=steps)
                outcomes.append(outcome)
                write_json(directory / "purchase_results.json", outcomes)
                trace.emit("score", "Product scored", condition="pcms", turn=turn, **outcome)
                if stop_on_miss and not passed:
                    break
                if turn+1 < len(row["questions"]):
                    save_purchase_evidence(memory, bundle, turn, question, purchase)
        scores = [int(o["passed"]) for o in outcomes]
        result = dict(case=f"Bundle {bundle}", bundle=bundle, mode="PCMS",
                      checkpoint="Linked diagnostic replay" if stop_on_miss else "Full bundle",
                      passed=score_bundle("webshop", scores), products_passed=sum(scores), products_total=len(scores),
                      tokens=MEMORY_TOKENS, purchases=outcomes)
        append_json(out / "results.jsonl", result)
        trace.emit("score", "Bundle scored", result=result)
        if cohort_manifest is None:
            manifest["status"] = "complete"
    except LabStopped:
        if cohort_manifest is not None:
            raise
        manifest["status"] = "stopped"
    except Exception as error:
        if cohort_manifest is None:
            manifest.update(status="failed", error=redact(str(error)))
        raise
    finally:
        if cohort_manifest is None:
            manifest["elapsed_seconds"] = prior_elapsed + monotonic() - start
            write_json(out / "manifest.json", manifest)
