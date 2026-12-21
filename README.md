# PR review agent

Reviews GitHub pull requests with Claude. It reads the diff together with the rest of the
repository, reports bugs, logic errors, security holes, performance problems and quality issues, and
suggests fixes. Works on Python, TypeScript and JavaScript.

You decide what happens to each finding in a web dashboard. Only findings you approve are posted to
the PR.

**Status:** phase 2 of 5. Next: measuring how good the reviews are on real PRs.

## Set up

Needs Python 3.12 or newer, Node 20.19 or newer, and git.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
npm install --ignore-scripts      # the JavaScript/TypeScript linter
cp .env.example .env              # then add your GitHub token and a dashboard password
```

Give it access to the Claude API, in one of two ways:

```bash
brew install anthropics/tap/ant && ant auth login   # or set ANTHROPIC_API_KEY in .env
```

## Run

```bash
.venv/bin/uvicorn app.main:app
```

Open http://localhost:8000 and sign in with `APP_PASSWORD` from `.env`. If you left it empty, the
server prints a new password each time it starts.

1. Paste the URL of a pull request.
2. Approve, edit or reject each finding. A rejection needs a reason, and every decision is kept.
3. Preview the exact text, then post it.

A review costs money on your Claude account. `MAX_COST_USD` caps each one, and the actual cost is in
the result.

| Status | Meaning |
|---|---|
| `completed` | The whole PR was reviewed. No findings means none were found. |
| `partial` | The findings are usable, but something was left out. See `coverage.incomplete`. |
| `failed` | There is no result. See `error`. |

### What gets posted

- One GitHub review, as a comment from the account that owns your token. It never approves or blocks
  the PR.
- Findings on changed lines become inline comments. The others go in the summary.
- A review can be posted once. After that its findings are locked.
- If the PR has new commits since the review, posting is refused. Review the PR again.
- If GitHub does not answer, the review is marked `unconfirmed`. Trying again first looks for the
  review on the PR, and posts only if it is not there.

### API

The same steps work without the dashboard. Every `/api` request needs the password as a bearer token.

```bash
export APP_PASSWORD=...   # the one from .env
alias agent='curl -s -H "Authorization: Bearer $APP_PASSWORD" -H "content-type: application/json"'
agent localhost:8000/api/reviews -d '{"pr_url": "https://github.com/owner/repo/pull/123"}'
agent localhost:8000/api/reviews/1
agent -X PATCH localhost:8000/api/findings/1 -d '{"status": "approved"}'
agent -X POST localhost:8000/api/reviews/1/publish     # posts to GitHub
```

All fields are described at http://localhost:8000/docs.

## How it works

```
PR URL -> fetch PR and check it out -> build context -> reviewer agent -> check findings
       -> you decide in the dashboard -> post to the PR
```

| Folder | What it does |
|---|---|
| `app/github` | Talks to GitHub, parses diffs, writes and posts the review |
| `app/web` | The dashboard: plain HTML forms, no JavaScript |
| `app/context` | Checks out the code, indexes definitions and usages, runs linters |
| `app/agents` | The agent loop, its tools and its prompts |
| `app/worker.py` | Takes queued reviews from the database, one at a time |

- **Context before the model.** Ordinary code works out what changed and who uses it, so the agent
  starts with the callers of every changed function.
- **Tools.** The agent can read files before and after the PR, search, and look up definitions and
  usages. It cannot write, run code or use the network.
- **Untrusted code.** Nothing from the PR is executed, and linters ignore its config files. The
  dashboard escapes all text from the PR and the model, and its pages cannot run scripts.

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
