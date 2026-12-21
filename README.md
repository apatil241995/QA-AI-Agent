# PR review agent

Reviews GitHub pull requests with Claude, or with a model at OpenAI, Groq, Ollama or NVIDIA. It
reads the diff together with the rest of the repository, reports bugs, logic errors, security holes, performance problems and quality issues, and
suggests fixes. Works on Python, TypeScript and JavaScript.

Paste the URL of a PR, or let reviews start by themselves when a PR is opened or updated. Either way,
you decide what happens to each finding in a web dashboard. Only findings you approve are posted to
the PR.

**Status:** all five phases are built and tested with stand-ins for the model providers and GitHub. Still to do:
the first reviews with the real services, and the first real scores, which decide whether the team of
agents becomes the default.

## Set up

Needs Python 3.12 or newer, Node 20.19 or newer, and git.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
npm install --ignore-scripts      # the JavaScript/TypeScript linter
cp .env.example .env              # then add your GitHub token and a dashboard password
```

Reviews use Claude unless you choose another model (see below). Give it access to the Claude API,
in one of two ways:

```bash
brew install anthropics/tap/ant && ant auth login   # or set LLM_API_KEY in .env
```

### Choose the model

Four settings in `.env` decide which model runs the agents. The same model does every job: the
reviewers, the checker and the judge in the evaluation.

| Setting | What it is |
|---|---|
| `LLM_PROVIDER` | `anthropic` (the default), `openai`, `groq`, `ollama` or `nvidia` |
| `LLM_MODEL` | The model's name as the provider writes it. For `anthropic` it is `claude-opus-5-5` if unset |
| `LLM_API_KEY` | Not needed for Ollama. For Claude, `ANTHROPIC_API_KEY` or `ant auth login` also work |
| `LLM_BASE_URL` | Only if the provider is somewhere else than its usual address, such as Ollama on another computer |

```bash
# Ollama on this computer: free, and the code never leaves it
LLM_PROVIDER=ollama
LLM_MODEL=qwen3

# Groq, OpenAI or NVIDIA: the model's name from the provider's list, and your key
LLM_PROVIDER=groq
LLM_MODEL=...
LLM_API_KEY=...
LLM_INPUT_PRICE=...      # optional: US dollars per million tokens, from the provider's price list
LLM_OUTPUT_PRICE=...
```

`.venv/bin/python -m app.check` then says whether the model can be used. It is free.

- **The model must be able to call tools.** The agents read the code through tools, and models other
  than Claude also hand in their answer through one. With a model that cannot, the review fails.
- **Cost.** Claude's prices are built in, and Ollama counts as free. For other models, set
  `LLM_INPUT_PRICE` and `LLM_OUTPUT_PRICE`. Without them the cost is guessed at $10 and $50 per
  million tokens, so `MAX_COST_USD` stops reviews early rather than late.
- **Effort.** `REVIEWER_EFFORT` and `VERIFIER_EFFORT` only apply to Claude. Other models think as
  much as they do by default.
- **Output limit.** Unless `MAX_OUTPUT_TOKENS` is set, other providers get no limit and use their
  own. Set it only within what the model allows.
- **Ollama** cuts long prompts without saying so when its context window is small, and a PR with
  its context is long. Start it with a larger one and pull the model first:
  `OLLAMA_CONTEXT_LENGTH=65536 ollama serve`, then `ollama pull qwen3`.
- **Quality.** The prompts were written for Claude, and how well other models review has not been
  measured. Run the evaluation with a model (see [Measure the reviews](#measure-the-reviews)) before
  you rely on it.
- **Your code goes to the provider you choose.** Use Ollama if it must stay on your computer.

## Run

```bash
.venv/bin/uvicorn app.main:app
```

Open http://localhost:8000 and sign in with `APP_PASSWORD` from `.env`. If you left it empty, the
server prints a new password each time it starts.

1. Paste the URL of a pull request.
2. Approve, edit or reject each finding. A rejection needs a reason, and every decision is kept.
3. Preview the exact text, then post it.

A review costs money at your model provider, except with Ollama. `MAX_COST_USD` caps each one, and the actual cost is in
the result.

| Status | Meaning |
|---|---|
| `completed` | The whole PR was reviewed. No findings means none were found. |
| `partial` | The findings are usable, but something was left out. See `coverage.incomplete`. |
| `failed` | There is no result. See `error`. |
| `held` | An automatic review that was not started. See `error`. |

### What gets posted

- One GitHub review, as a comment from your GitHub App, or from the account that owns your token. It
  never approves or blocks the PR.
- Findings on changed lines become inline comments. The others go in the summary.
- A review can be posted once. After that its findings are locked.
- If the PR has new commits since the review, posting is refused. Review the PR again. The agents are
  told which findings you posted or rejected before, so that they do not raise them again.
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

## Automatic reviews

With a GitHub App, a review starts when a PR is opened, reopened, marked as ready or gets new
commits. Nothing is posted by itself: findings wait for you in the dashboard.

### What starts, and what does not

| Rule | Why |
|---|---|
| Only repositories in `AUTO_REVIEW_REPOS` | Being installed somewhere is not enough to send code to the model provider |
| Not drafts, and not PRs from forks | Anyone can open a PR from a fork, which would let strangers spend your money |
| Not updates from Dependabot or Renovate | They come in large numbers and would use up the daily limit |
| Only while `AUTO_REVIEW_DAILY_COST_USD` has room for a full `MAX_COST_USD` | Limits what 24 hours of automatic reviews can cost |
| Each commit once, after a wait of `AUTO_REVIEW_WAIT_SECONDS` | Several pushes in a row become one review |

A review that is held back shows up as "Not started" with the reason, and you can start it with one
click. Reviews you start yourself follow none of these rules and go first in the queue.

### Set it up

1. **Make the server reachable.** GitHub has to reach `/webhooks/github` over HTTPS. If the server
   runs on your own computer, use a tunnel, for example:

   ```bash
   brew install cloudflared
   cloudflared tunnel --url http://localhost:8000   # prints an address, new at each start
   ```

   The dashboard stays private: under any other host name than those in `ALLOWED_HOSTS`, the server
   answers only to `/webhooks/github`. This relies on the tunnel passing on the original host name,
   so do not use options that rewrite it.

2. **Register the App.** Open this link with your address in place of `YOUR-HOST`. The permissions
   and the event are filled in. Choose a name, any homepage URL and a webhook secret
   (`openssl rand -hex 32`).

   ```
   https://github.com/settings/apps/new?public=false&webhook_active=true&webhook_url=https://YOUR-HOST/webhooks/github&contents=read&pull_requests=write&events[]=pull_request
   ```

   For an organization, start the link with `https://github.com/organizations/NAME/settings/apps/new`.

3. **Create a private key** on the App's page and keep the file outside this folder. Then install the
   App on the repositories you want ("Install App").

4. **Fill in `.env`** and restart the server:

   ```bash
   GITHUB_APP_ID=123456
   GITHUB_APP_PRIVATE_KEY_PATH=~/keys/pr-review-agent.pem
   GITHUB_WEBHOOK_SECRET=...            # the same as on GitHub
   AUTO_REVIEW_REPOS=owner/repo, owner/other
   ```

5. **Check it:** `.venv/bin/python -m app.check` says what is missing. It is free.

### Good to know

- **The App replaces the token** where it is installed. Each job gets its own one-hour token for one
  repository. Only posting gets one that can write.
- **If the server was off,** GitHub does not repeat its events. The server looks for missed ones at
  the start and every ten minutes, and asks GitHub to send them again. This works for three days.
- **If nothing happens,** look at the App's page on GitHub, under Advanced, Recent Deliveries. The
  answer to each event says what was done with it, or why it was ignored.
- **Without an App,** a webhook in the settings of one repository works too, together with
  `GITHUB_TOKEN`. Choose the content type `application/json` and only "Pull requests" events. Missed
  events are then not repeated.

## How it works

```
PR URL or event -> fetch PR and check it out -> build context -> reviewer agent -> check findings
       -> you decide in the dashboard -> post to the PR
```

| Folder | What it does |
|---|---|
| `app/github` | Talks to GitHub, parses diffs, writes and posts the review |
| `app/web` | The dashboard: plain HTML forms, no JavaScript |
| `app/context` | Checks out the code, indexes definitions and usages, runs linters |
| `app/agents` | The agent loop, its tools and prompts, the team and its checker |
| `app/llm` | Talks to the model: Claude, or OpenAI, Groq, Ollama and NVIDIA through their shared API |
| `app/worker.py` | Takes queued reviews from the database, one at a time |
| `app/automatic.py` | The rules for reviews that nobody asked for |
| `app/api/webhooks.py` | Receives events from GitHub and checks their signature |
| `evals` | Measures the agent on real PRs. Not needed to run the app |

- **Context before the model.** Ordinary code works out what changed and who uses it, so the agent
  starts with the callers of every changed function.
- **Tools.** The agent can read files before and after the PR, search, and look up definitions and
  usages. It cannot write, run code or use the network.
- **Untrusted code.** Nothing from the PR is executed, and linters ignore its config files. The
  dashboard escapes all text from the PR and the model, and its pages cannot run scripts.

Usages are matched by name and import, not by type, and each one says how it was matched.

### One agent or a team

`REVIEW_MODE` in `.env` decides who reviews. `team` is an experiment until it has beaten `single` in
the evaluation.

| Mode | Who reviews |
|---|---|
| `single` | One agent that looks at everything. The default |
| `team` | Four reviewers at the same time (correctness, security, performance, effects on other files), then a checker that tries to prove each finding wrong |

- **Same limit.** `MAX_COST_USD` is for the whole review. The reviewers share three quarters of it,
  and the checker gets the rest.
- **Shared context.** The reviewers get the same prompt up to their own task. The first one fills the
  prompt cache, and the others start as soon as its answer begins.
- **The checker** removes false alarms and duplicates, and sets the severity. When it cannot tell, it
  keeps the finding with low confidence. What it ruled out, and why, is at the bottom of the review.
- **Failures.** If a reviewer or the checker fails, the review is `partial` and says what is missing.
  Findings are never lost because the checker failed.

## Measure the reviews

`evals/cases` holds real, merged PRs, pinned to exact commits. Most are known to have introduced a
bug, because a later PR fixed it and says so. The others are believed to be sound.
[evals/CASES.md](evals/CASES.md) lists them all with their labels.

```bash
.venv/bin/python -m evals check                      # free: are all cases usable?
.venv/bin/python -m evals confirm                    # after you have read evals/CASES.md
.venv/bin/python -m evals run baseline --budget 20   # costs money: review and grade
.venv/bin/python -m evals label baseline             # judge what the agent found beyond the labels
.venv/bin/python -m evals save-labels baseline       # add your judgements to the cases
.venv/bin/python -m evals grade baseline --budget 2  # score again with them
```

To find out whether a change is an improvement, run both versions on the same PRs:

```bash
.venv/bin/python -m evals run one-agent --mode single --repeats 2 --budget 100
.venv/bin/python -m evals run team --mode team --repeats 2 --budget 100
.venv/bin/python -m evals compare one-agent team     # free
```

The second version wins only if it catches more known bugs or reports fewer wrong findings, by more
than luck explains, and is not worse at the other. With few PRs that takes a big difference: on
known bugs, at least five that only the second version catches. Judge the new findings of both runs
with `label` first.

- **Cost.** `--budget` is a hard limit in US dollars: a review starts only if its own cap still fits.
  Start with a few cases (`--only ID ID`) to see what one costs.
- **Stopped or failed?** Run the same command again. Finished reviews are kept, and `--retry-failed`
  repeats the failed ones.
- **Comparing versions.** Give each version its own run name. A run refuses to continue after the
  code or settings have changed, so its score always belongs to one version.
- **Safe.** A run reads public code and cannot post to GitHub.

Results are in `data/evals/<name>/report.md`:

| Number | Meaning |
|---|---|
| Known bugs caught | How many of the labelled bugs the agent reported, with the likely range |
| Findings that are useful | The share that are real problems. A range, while some are not judged yet |
| Wrong or repeated findings per PR | False alarms and duplicates |
| New findings nobody has judged | They match no label, so a person has to decide. Use `label` |
| Not scored | Reviews that failed. They are never counted as "found nothing" |

The model decides only whether a finding describes the same problem as a label. People decide what is a
real problem. The report lists the decisions worth checking by hand.

**Add a case:** `python -m evals add PR_URL`, fill in the labels in the new file, then `check`. Use
recent PRs, because the model may remember older ones. Private PRs go to `evals/cases/private`, which
git ignores. `save-labels` without a name turns your own dashboard decisions into cases.

## Develop

```bash
.venv/bin/pytest            # no network, no cost
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

- **New language:** add an adapter in `app/context/languages` and list it in `__init__.py`.
- **Changed a table:** run `.venv/bin/alembic revision --autogenerate -m "what changed"`. The app
  applies migrations when it starts.
- Run a single server process. The worker assumes it is the only one.
