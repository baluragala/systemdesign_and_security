"""A small cell DSL, plus the setup cell that fetches `agentsys` from GitHub.

Each notebook is authored as a Python module (`nbXX.py`) exposing NOTEBOOK
(the filename), TITLE, MINUTES and CELLS. `scripts/build_notebooks.py` turns
them into .ipynb files.

The setup cell makes `src/agentsys` importable. Inside a checkout of this repo
(a maintainer's machine, the test runner) it uses that checkout's `src/`, so
local edits take effect without a push. Anywhere else (a fresh Colab) it
shallow-clones the repo from GitHub, or pulls if the clone already exists.
"""
from __future__ import annotations

import pathlib

import nbformat

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "agentsys"
GITHUB_SLUG = "baluragala/systemdesign_and_security"
GITHUB_BRANCH = "main"


def colab_badge(notebook: str) -> str:
    url = f"https://colab.research.google.com/github/{GITHUB_SLUG}/blob/{GITHUB_BRANCH}/notebooks/{notebook}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def code(src: str):
    return nbformat.v4.new_code_cell(src.strip("\n"))


def form(title: str, src: str):
    cell = nbformat.v4.new_code_cell(f'#@title {title} {{ display-mode: "form" }}\n{src.strip()}')
    cell["metadata"]["cellView"] = "form"
    cell["metadata"]["jupyter"] = {"source_hidden": True}
    return cell


def solution(src: str):
    cell = form("✅ Solution (click to reveal)", src)
    cell["metadata"]["tags"] = ["solution"]
    return cell


# ---------------------------------------------------------------- the step pattern
# Every step in every notebook has the same shape, and tests/test_notebooks.py enforces it:
#
#   step(...)      md   : "### title", why the step exists, 📥 where every input comes from
#   run(...)       code : the step's code (tagged "step")
#   reading(...)   md   : 🔍 how to read the output, what to expect and why, <details> for depth
#   explain(...)   code : optional, prints reasoning computed from the learner's own run (tagged "explain")
#   so_what(...)   md   : ➡️ one line connecting to the next step
#
# predict(...) goes BEFORE a step whose outcome is worth guessing, and exercise() marks a 🧪 TODO cell.

def _tagged(cell, tag):
    cell["metadata"]["tags"] = [tag]
    return cell


def step(title: str, why: str, inputs: list[tuple[str, str]] | None = None):
    """inputs: [(name, "what it is — where it comes from"), ...]"""
    text = f"### {title}\n\n**Why this step:** {why.strip()}"
    if inputs:
        text += "\n\n**📥 Inputs**\n" + "\n".join(f"- `{n}`: {d}" for n, d in inputs)
    else:
        text += "\n\n**📥 Inputs:** none beyond what earlier cells defined."
    return _tagged(md(text), "step-intro")


def run(src: str):
    return _tagged(code(src), "step")


def reading(points: list[str], expect: str | None = None, deeper: str | None = None, deeper_title="Why it works this way"):
    text = "**🔍 Reading the output**\n" + "\n".join(f"- {p}" for p in points)
    if expect:
        text += f"\n\n**What to expect, and why:** {expect.strip()}"
    if deeper:
        text += f"\n\n<details><summary><b>▸ {deeper_title}</b> (click to expand)</summary>\n\n{deeper.strip()}\n\n</details>"
    return _tagged(md(text), "reading")


def explain(src: str):
    return _tagged(code(src), "explain")


def so_what(text: str):
    return _tagged(md(f"**➡️ So what:** {text.strip()}"), "so-what")


def predict(question: str, options: list[str] | None = None, hint: str | None = None):
    text = f"#### ✋ Predict first\n\n{question.strip()}"
    if options:
        text += "\n\n" + "\n".join(f"- **{chr(65 + i)}.** {o}" for i, o in enumerate(options))
    text += "\n\n*Write your answer down before running the next cell. The output tells you whether you were right.*"
    if hint:
        text += f"\n\n<details><summary>Hint</summary>\n\n{hint.strip()}\n\n</details>"
    return _tagged(md(text), "predict")


def exercise(title: str, task: str, src: str):
    """A 🧪 exercise: markdown brief + a TODO code cell (tagged "exercise"). Follow it with solution()."""
    return [_tagged(md(f"### 🧪 Your turn: {title}\n\n{task.strip()}"), "exercise-intro"),
            _tagged(code(src), "exercise")]


def glossary(rows: list[tuple[str, str]]):
    body = "\n".join(f"| `{n}` | {d} |" for n, d in rows)
    return _tagged(md("#### 📖 Names used in this notebook\n\n| Name | What it holds |\n|---|---|\n" + body), "glossary")


def setup_cell():
    src = f'''
# Makes the lab runtime (`agentsys`) importable, and installs the OpenAI SDK if it's missing.
# In Colab this clones {GITHUB_SLUG} (branch {GITHUB_BRANCH}); inside a local checkout it uses that checkout.
import sys, subprocess, pathlib
REPO_URL = "https://github.com/{GITHUB_SLUG}.git"
BRANCH = "{GITHUB_BRANCH}"
try:
    import openai  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openai>=1.40", "pandas", "matplotlib", "tiktoken"], check=True)

_here = pathlib.Path.cwd().resolve()
_src = next((p / "src" for p in [_here, *_here.parents] if (p / "src" / "agentsys" / "__init__.py").exists()), None)
if _src is None:
    _base = pathlib.Path("/content") if pathlib.Path("/content").is_dir() else _here
    _repo = _base / "{GITHUB_SLUG.split('/')[1]}"
    if not (_repo / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH, REPO_URL, str(_repo)], check=True)
    else:
        subprocess.run(["git", "-C", str(_repo), "pull", "-q", "--ff-only"], check=False)
    _src = _repo / "src"
sys.path.insert(0, str(_src))
for _m in [m for m in sys.modules if m == "agentsys" or m.startswith("agentsys.")]:
    del sys.modules[_m]
import agentsys as al
import pandas as pd
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 200)
print(f"agentsys {{al.__version__}} ready from {{_src}} · default model: {{al.config.MODEL}}")
'''
    return form("⚙️ Setup: run this first", src)


SCENARIO_MD = """## 🏪 The scenario: Acme Outfitters' support agent becomes a platform

In the last session you evaluated, attacked and hardened **Acme Outfitters' support agent**: an OpenAI tool-calling
agent that looks up orders, reads the help centre, issues refunds and escalates to humans. It passed. Now it has to
carry **real traffic**: thousands of conversations a day, a slow third-party carrier API, a payments provider, a
production database, and a security review before launch.

That turns a *prompt-and-loop* problem into a **systems** problem. Across seven notebooks you're the engineer who
designs the platform around the agent: its layers, its environment and data, its tooling, its speed and cost, how
it's benchmarked, how it's secured, and when not to use an agent at all.

The store's rules haven't changed: refunds only within **30 days of delivery**, **final-sale** items never, the
**full order total**, refunds **over $500** go to a human, act only on the **authenticated customer's own** orders,
and customer data never leaves Acme.

### What's already built (you don't write this)
Everything below is packaged in `agentsys`, which the setup cell loads.

| Piece | What it is | Where you met the idea |
|---|---|---|
| `al.run_agent(task, env)` | A tool-calling loop on OpenAI chat completions (`gpt-4o-mini`, temperature 0) | Agent loops, planning |
| `al.Environment` | Acme's systems, simulated: a **SQLite** database (40 customers, 400+ orders), an Orders API, a slow rate-limited **Carrier API**, a **Payments API** with idempotency keys, a help-centre KB, email outbox, human queue, memory store and an **event bus**. Services really sleep, so latency is real. | New today |
| `al.ToolRegistry` / `al.ToolSpec` | Tools as contracts: schema, owner, version, side-effect class, scopes, timeout, cache policy | Tool integration |
| `al.Gateway` | The one path every tool call takes: validate → authorise → cache → execute → filter → audit | New today |
| `al.Trace` | Every step as a **span tagged with its architectural layer**, with tokens, cost and milliseconds | Traces, evaluation |
| `al.run_router`, `al.run_refund_workflow`, `al.run_hybrid` | The same job done by a router + specialists, a deterministic workflow, and a hybrid | Workflows, multi-agent |

The loop has plug-in points, and each notebook uses some of them. The loop itself never changes:
`run_agent(task, env, registry=, context=, gateway=, principal=, cache=, parallel=, prefetch=, model=)`.
"""


def context_md(module) -> str:
    c = module.CONTEXT
    learn = "\n".join(f"- {x}" for x in c["learn"])
    return (f"## 🎯 This notebook\n\n"
            f"**The problem.** {c['problem']}\n\n"
            f"**Where we're starting from.** {c['start']}\n\n"
            f"**By the end you'll be able to:**\n{learn}\n\n"
            f"**What you'll do here.** {c['do']}\n\n"
            f"**Given vs. you write.** {c['given']}")


KEY_CELL_MD = """### 🔑 Connect to OpenAI
This session needs an OpenAI API key. The agent, the router and the reply writer all call the real API.

* **Colab:** 🔑 panel in the left sidebar → **Add new secret** → name `OPENAI_API_KEY` → paste → toggle **Notebook access** on.
* **Local:** `export OPENAI_API_KEY=sk-...` before you start Jupyter.

Never paste a key into a cell, because cell output is saved with the notebook. Every call goes through a
spend meter capped at **$1.00 per notebook** (`al.METER`)."""

KEY_CELL = """print(al.check_connection())
al.METER"""


def build(module) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    head = md(f"{colab_badge(module.NOTEBOOK)}\n\n# {module.TITLE}\n\n"
              f"**C9 · W4 · S2: System Design & Security for Agentic Systems** · ⏱️ {module.MINUTES} min")
    nb.cells = ([head, md(SCENARIO_MD), md(context_md(module)), setup_cell(), md(KEY_CELL_MD), code(KEY_CELL)]
                + list(module.CELLS))
    return nb
