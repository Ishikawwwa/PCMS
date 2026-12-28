from copy import deepcopy
from types import SimpleNamespace

from .run_webshop_mage import IrreversibleCheckout


class FixtureAgent:
    def __init__(self, max_verify_retries):
        self.max_verify_retries = max_verify_retries
        self.session_id = "current"
        self.webshop_env = SimpleNamespace(sessions={
            "previous": {"page_type": "end", "asin": "committed"},
            "current": {"page_type": "init"},
        })
        self.subtask_idx = 1
        self._task_start_node_id = 4
        self.exploration_tree = SimpleNamespace(nodes={0: SimpleNamespace(node_id=0)})
        record = SimpleNamespace(subtask_idx=0, parent_node_id=0)
        self.shared_state = SimpleNamespace(subtask_tree=SimpleNamespace(active_records=lambda: [record]))

    def _get_env_snapshot(self):
        return {"sessions": deepcopy(self.webshop_env.sessions), "session_id": self.session_id}

    def _on_backtrace_env_restore(self, snapshot):
        self.webshop_env.sessions = deepcopy(snapshot["sessions"])

    def _restore_context(self, target_step, task):
        return target_step

    def forward(self, task, action):
        self.webshop_env.sessions["current"]["page_type"] = action
        return "observed"


class Agent(IrreversibleCheckout, FixtureAgent):
    pass


def test_sale_closes_current_turn_even_if_storefront_reward_is_zero():
    agent = Agent()
    task = SimpleNamespace(completion="active")
    agent.forward(task, "item")
    assert task.completion == "active"
    agent.forward(task, "end")
    assert task.completion == "completed"
    assert agent.max_verify_retries == 0


def test_exploration_backtrace_preserves_committed_purchase():
    agent = Agent()
    assert isinstance(agent._restore_context(0), str)
    assert agent._restore_context(4) == 4
    stale = {"sessions": {"previous": {"asin": "overwritten"}, "current": {"page_type": "search"}},
             "session_id": "current"}
    agent._on_backtrace_env_restore(stale)
    assert agent.webshop_env.sessions["current"]["page_type"] == "search"
    assert agent.webshop_env.sessions["previous"]["asin"] == "committed"
    stale["session_id"] = "previous"
    agent._on_backtrace_env_restore(stale)
    assert agent.webshop_env.sessions["current"]["page_type"] == "init"
    assert agent.webshop_env.sessions["previous"]["asin"] == "committed"
