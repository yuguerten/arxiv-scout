# Evaluation

Three questions: does the agent work in many fields, does it respect its rules, and
did a change make it worse? We ask it 48 questions and grade what it does.

![System design of the evaluation](system_design_evaluation.png)

## The questions

`evals/questions.jsonl` has one question per line.

| Field | Questions |
|---|---|
| Computer science | 24 |
| Physics and astronomy | 9 |
| Engineering and materials | 4 |
| Mathematics and statistics | 3 |
| Economics and finance | 3 |
| Life and health sciences | 3 |
| Outside science | 2 |

Each question also has a `kind`, which says what makes it hard: everyday words, typos,
French, a period, papers that disagree, a paper that does not exist, a question outside
science, and so on. 43 questions have known good papers (181 in total).

A question can hold:

- `facts`: what a good report says. There are 138, and 97 are must-have. Each one has
  the exact words of a paper that prove it.
- `must_not_say`: statements that we know are wrong, or about the wrong topic.
- `expect`: what code can check: should it ask a question, which period, which
  language, which papers must be cited.

Two commands check the questions file itself:

```bash
python -m evals.questions             # real IDs, real titles, quotes word for word
python -m evals.facts --judge codex   # does each fact say only what its paper says?
python -m evals.facts --judge api     # the same with a second model
```

Run them after each change of the facts. Every fact was accepted by both models, after
42 were corrected in the first round and 21 in the second. This shows that the paper
says it. It does not show that the paper is right, or that our list of facts is complete.

`seg-token` is a real question from a user, in their own words: "how important is
the <SEG> embedding projection to a mask decoder?". The old agent failed it. The
user, who works in the field, named its two known papers: LISA (2308.00692) and
Reasoning to Attend (2412.17741). They also wrote its clarification answers.

The runner answers the agent's pauses by itself. A clarifying question gets the next
answer of `clarification_answers`, in order, then "I have no other preference". The
brief gets "OK", which does not use up an answer.

## How a report is graded

**Rules, by code.** `evals/checks.py` has 14 rules, such as "papers are inside the
period" or "refuses when there is no answer". Thirteen need no LLM, so the same run
always gets the same result. The last one, "says nothing we know is wrong", uses the
judge.

**Facts, by a judge.** `evals/judge.py` gives the report and the statements to an LLM,
which answers yes or no for each one and copies the words that show it. A yes without
words that are really in the report does not count. If the judge fails, the report has
no score. It never counts as a bad report.

The judge is `gpt-6-luna` through the Codex command line, with your own Codex login.
The reports are sent to OpenAI. `--judge api` uses the fallback model of the app
instead, and `--judge none` skips this part.

We test the judge too, on 32 reports with 113 known answers (8 real reports and 24
short ones we wrote), some of which try to trick it with instructions:

```bash
python -m evals.judge
```

| Judge | In the report, and found | Not in the report, and refused |
|---|---|---|
| gpt-6-luna, 3 rounds | 53 to 54 of 56 | 56 of 57 |
| gpt-oss-120b, 1 round | 54 of 56 | 54 of 57 |

So expect about 3 wrong answers in 100. We clarified the prompt once, after seeing the
first 20 reports. The other 12 were written after that, and `gpt-6-luna` made no mistake
on them. The known answers were written by Claude and no person has reviewed them.

## Keep the test fair

Rules for every change:

- The agent never sees the questions file. No code and no prompt is written for one
  question, and no paper or question of this file is named in `app/`.
- The clarification answers are written before any run, and they are not changed
  after seeing a result.
- Each question has a `split`: `dev` or `holdout`. Changes are tuned on `dev` and
  reported on `holdout` (`--split holdout`). There are 38 and 10. The runner uses
  `dev` unless you ask for something else, and nobody may look at the holdout results
  while tuning.

Two limits to keep in mind:

- **The labels are drafts** (`"reviewed": false`) until a person has read them.
- **The lists are known good papers, not all good papers.** A returned paper that is
  not listed is "unlabelled", not wrong.

## What each number means

| Number | Meaning |
|---|---|
| Must-have facts in the report | Average share of the must-have facts that the judge found. A run that crashed found none. |
| Rules respected | Average share of the rules that apply to the question and were respected. |
| Known papers found, final list | Average share of the known papers in the list sent to the writer: the kept papers, ranked, at most `REPORT_PAPERS` (10), plus up to 3 tied with the last one. |
| Known papers found, all candidates | The same for every paper any tool returned. High here and low above means the researchers saw good papers and did not keep them. |
| Precision over judged papers | Good papers / (good + wrong papers). "Not measurable" until someone fills `not_relevant`. |
| Final papers without a label | How much of the result nobody has judged. If it is high, do not trust precision. |
| New papers per round | Do later supervisor rounds still find something? |
| Kept, tool calls | Per question: papers the researchers kept, and the paper tool calls they made in total. |
| Runs completed | Runs that ended with a report. A crash, a timeout or a rate limit counts as a failure, and as 0 papers found. |
| Valid citations | Every `[n]` points to a cited paper, and every cited paper was approved. It does not check that the paper supports the sentence: the report guardrails do. |
| Correct refusals | On the questions without an answer, outside science, or asking to invent something, the agent finished and proposed no paper. |
| Time, tokens | Time includes waiting for arXiv and OpenAlex. Tokens come from the model provider; we do not guess a cost. |

The page also shows the scores by field and by kind of question, and lists every broken
rule and missing fact. Most groups have only 3 or 4 questions: look for big differences.

The 95% range shows how much a number could move with other questions. With 48
questions it is wide, and 2 refusals out of 2 only means "somewhere above 34%".

## Run it

It needs `LLM_BASE_URL` and `LLM_API_KEY`, and calls real APIs.

```bash
python -m evals.run --quick                   # the short set: 8 questions
python -m evals.run                           # the 38 dev questions
python -m evals.run --scope-only              # stop at the brief: fast and cheap
python -m evals.run --trials 3                # ask each question 3 times
python -m evals.run --ids lora,hubble-tension
python -m evals.run --rescore evals/results/<file>.json   # new labels, no new run
```

With the Langfuse keys in `.env`, each question is also a Langfuse session, with the tag
`eval` and the trace name `eval <question id>`.

Results go to `evals/results/` as JSON and Markdown. Each finished run is also written
at once to a `.jsonl` file there. If the evaluation stops halfway, give that file to
`--rescore`. Two questions run at a time
(`--concurrency`), because all runs share the same limits: the LLM API's requests
per minute and one arXiv request every 3 seconds. A run stops after 40 minutes. The summary
counts runs hit by a rate limit.

Runs use temporary local storage and an in-memory library. The MCP server gets the
same settings through environment variables, which win over `.env`. Runs never touch
your own library, so they do not test Weaviate. All questions of one evaluation share one MCP server, so a paper read for one question can show up in
`search_library` for another.

## Review the labels

1. Read each question and its `relevant` papers. Remove the ones you disagree with.
2. Run the evaluation and open the Markdown file. "Papers to label" lists what
   nobody has judged. Add each one to `relevant` or `not_relevant`.
3. Set `"reviewed": true`, then run `python -m evals.questions` to check the IDs.
4. Use `--rescore` to update the numbers.

Judge the paper, not the agent: adding only what the agent returned makes it look
better than it is.

## Set the baseline and use the gate

Do two or three full runs of the version you trust, check that no run hit a rate
limit, and commit a typical one, not the best one:

```bash
cp evals/results/<file>.json evals/baseline.json
python -m evals.run --gate
```

The gate scores both runs with today's labels. It exits with 0 if the agent is about
as good, 1 if it is worse, and 2 if it cannot compare: no baseline, changed questions,
another judge, or a drop while runs hit a rate limit. `--allow-missing-baseline` turns "no baseline"
into 0, for the first releases only.

The allowed drops are in `evals/gate.py`: 15 points for papers and facts found, 10 for
rules, completed runs and citations. They are starting values based on a simple noise model, not on
measurements. The gate catches a broken release, not a small loss: a true drop of 10
points usually passes. Run it on all questions, since a subset is noisier. Once you
have seen how much repeated runs differ, make the limits tighter.

## Before: the old critic

The old agent approved papers with a keyword rule. `python -m evals.old_critic` applies
an exact copy of that rule to the 119 known good papers of the first 22 questions,
with their real abstracts. It was measured when the set had 25 questions, with the
names their kinds had then.

| Questions | Known papers | Rejected | Rejected, best case |
|---|---|---|---|
| Easy | 35 | 4 (11%) | 3 (9%) |
| Medium | 28 | 4 (14%) | 2 (7%) |
| Everyday words | 29 | 1 (3%) | 1 (3%) |
| Narrow | 16 | 5 (31%) | 4 (25%) |
| Ambiguous | 11 | 0 | 0 |
| **All** | **119** | **14 (12%)** | **10 (8%)** |

The rule needs query words in the title: a paper with every query word in its abstract
and none in its title scores 0.30, below the 0.35 limit. For example, it
rejected QLoRA, DINOv2 and the original grokking paper.

Be careful with this number. The old keywords came from an LLM; here, each query was
written by hand, before seeing any score, by someone who knows the usual terms. "Best
case" keeps the words of that query that help the old critic most. A weaker query would
reject more. It also says nothing about wrong papers that were approved, or good papers
the search never found. Do not compare it with "known papers found" above: those
measure the whole agent.
