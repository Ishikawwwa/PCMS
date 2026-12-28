import pytest

from .backpack import Backpack, Source
from .backpack_experiment import checkpoint


def test_linked_judgment_and_committed_source_share_budget():
    pack = Backpack()
    fact = Source("measurement-1", "Latency 32 ms")
    pack.commit(fact)
    pack.consider("replica", "within limit", [fact, Source("rule-3", "Limit 40 ms")])
    full = pack.pack("background", len, 300)
    assert "[rule-3] Limit 40 ms" in full and "[measurement-1] Latency 32 ms" in full
    small = pack.pack("background", len, 48)
    assert "Committed" in small and "Prior judgment" not in small and len(small) <= 48
    with pytest.raises(ValueError):
        pack.commit(Source("measurement-1", "Latency 71 ms"))


def test_first_checkout_cutoff_excludes_later_judgments_and_actions():
    def event(seq, title, **fields):
        return {"seq": seq, "title": title, "data": {"bundle": 1, "turn": 0, **fields}}
    events = [event(1, "Product session started"), event(2, "WebShop action", step=0, action_menu={}),
              event(3, "WebShop response", action=2), event(4, "Observed alternatives compared", step=0),
              event(5, "Observed alternatives compared", step=1),
              event(6, "WebShop action", step=1, action_menu={"x": "click[Buy Now]"}),
              event(7, "WebShop response", action=6)]
    step, saved = checkpoint(events, 1, 0)
    assert step == 1 and list(saved["actions"]) == [2] and list(saved["observations"]) == [2]
    assert [row["step"] for row in saved["comparison_history"]] == [0]
