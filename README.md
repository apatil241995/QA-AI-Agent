# PR review agent

Reviews GitHub pull requests with Claude. It reads the diff together with the rest of the
repository, reports bugs, logic errors, security holes, performance problems and quality issues, and
suggests fixes. Works on Python, TypeScript and JavaScript.

**Status:** phase 1 of 5. Submit a PR URL and get structured findings through the API. Nothing is
posted to GitHub yet. Next: a dashboard to approve findings and post them.

## Set up

Needs Python 3.12 or newer, Node 20.19 or newer, and git.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
npm install --ignore-scripts      # the JavaScript/TypeScript linter
cp .env.example .env              # then add your GitHub token
```

Give it access to the Claude API, in one of two ways:

```bash
brew install anthropics/tap/ant && ant auth login   # or set ANTHROPIC_API_KEY in .env
```

## Run

```bash
.venv/bin/uvicorn app.main:app
```

```bash
curl -s localhost:8000/api/reviews -H 'content-type: application/json' \
  -d '{"pr_url": "https://github.com/owner/repo/pull/123"}'
curl -s localhost:8000/api/reviews/1 | python3 -m json.tool
```

Or use the forms at http://localhost:8000/docs.

A review costs money on your Claude account. `MAX_COST_USD` caps each one, and the actual cost is in
the result.

| Status | Meaning |
|---|---|
| `completed` | The whole PR was reviewed. No findings means none were found. |
| `partial` | The findings are usable, but something was left out. See `coverage.incomplete`. |
| `failed` | There is no result. See `error`. |

## How it works

```
PR URL -> fetch PR and check it out -> build context -> reviewer agent -> check findings -> database
```

| Folder | What it does |
|---|---|
| `app/github` | Talks to GitHub and parses diffs |
| `app/context` | Checks out the code, indexes definitions and usages, runs linters |
| `app/agents` | The agent loop, its tools and its prompts |
| `app/worker.py` | Takes queued reviews from the database, one at a time |

- **Context before the model.** Ordinary code works out what changed and who uses it, so the agent
  starts with the callers of every changed function.
- **Tools.** The agent can read files before and after the PR, search, and look up definitions and
  usages. It cannot write, run code or use the network.
- **Untrusted code.** Nothing from the PR is executed, and linters ignore its config files.

Usages are matched by name and import, not by type, and each one says how it was matched.

## Develop

```bash
.venv/bin/pytest            # no network, no cost
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

- **New language:** add an adapter in `app/context/languages` and list it in `__init__.py`.
- **Changed a table:** run `.venv/bin/alembic revision --autogenerate -m "what changed"`. The app
  applies migrations when it starts.
- Run a single server process. The worker assumes it is the only one.
