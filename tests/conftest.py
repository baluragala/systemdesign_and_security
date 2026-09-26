import pytest

import agentsys as al
from fake_openai import FakeOpenAI


@pytest.fixture(autouse=True)
def fake_client():
    al.llm.set_client(FakeOpenAI())
    al.METER.__init__()
    old = al.config.LATENCY_SCALE
    al.config.LATENCY_SCALE = 0.0
    yield
    al.config.LATENCY_SCALE = old
    al.llm.set_client(None)
