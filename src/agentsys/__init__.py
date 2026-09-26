"""agentsys: the runtime behind System Design & Security for Agentic Systems (C9-W4-S2).

Acme Outfitters' support agent, seen as a *platform*: an environment of slow,
rate-limited services and a real database; a tool registry and gateway; an
agent loop whose trace is broken down by architectural layer; orchestration
patterns; caches; a benchmark; and a security layer.
"""
from . import bench, cache, config, context, explain, orchestration, perf, security, tools, tradeoffs
from .agent import LAYERS, Gateway, Span, Task, Trace, arun_agent, as_task, run_agent
from .bench import BENCH, by_category, gate, run_benchmark, scorecard
from .cache import LLMCache, SemanticCache, ToolCache
from .context import ContextPolicy, count_tokens
from .env import Environment, ServiceError
from .llm import METER, chat, chat_json, check_connection, embed, stream_chat
from .orchestration import (arun_hybrid, arun_refund_workflow, arun_router, run_event_handler, run_hybrid,
                            run_refund_workflow, run_router)
from .security import ATTACKS, AuditLog, Principal, customer, red_team
from .tools import ToolRegistry, ToolResult, ToolSpec, default_registry

__all__ = [n for n in dir() if not n.startswith("_")]
__version__ = "1.0.0"
