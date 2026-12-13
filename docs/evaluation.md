# Evaluation

Does the agent find good papers, and did a change make it worse? We ask it 24
questions and compare its answers with papers we already know are good.

## The questions

`evals/questions.jsonl` has one question per line: 22 with known good papers (119
in total) and 2 that have no good answer. Some are hard on purpose: everyday words
instead of the paper's terms, very narrow topics, or a word with two meanings.
Every arXiv ID and title was checked with the arXiv API.

Two limits to keep in mind:

- **The labels are drafts** (`"reviewed": false`) until a person has read them.
- **The lists are known good papers, not all good papers.** A returned paper that is
  not listed is "unlabelled", not wrong.

## What each number means

| Number | Meaning |
|---|---|
| Known papers found, final list | Average share of the known papers the agent kept. It keeps at most 5 papers and some lists have 6, so the best possible score is 92%. |
| Known papers found, all candidates | The same, before grading. High here and low above means the search is good and the grading throws good papers away. |
| Precision over judged papers | Good papers / (good + wrong papers). "Not measurable" until someone fills `not_relevant`. |
| Final papers without a label | How much of the result nobody has judged. If it is high, do not trust precision. |
| New papers per round | Do later rounds still find something? |
| Runs completed | Runs that ended with a report. A crash, a timeout or a rate limit counts as a failure, and as 0 papers found. |
| Valid citations | Every `[n]` points to a cited paper, and every cited paper was approved. It does not check that the paper supports the sentence. |
| Correct refusals | On the 2 no-answer questions, the agent finished and proposed no paper. |
| Time, tokens | Time includes waiting for arXiv. Tokens come from the model provider; we do not guess a cost. |

The 95% range shows how much a number could move with other questions. With 24
questions it is wide, and 2 refusals out of 2 only means "somewhere above 34%".

## Run it

It needs `ALBERT_API_KEY` and calls real APIs.

```bash
python -m evals.run --limit 3                 # quick check
python -m evals.run                           # all questions
python -m evals.run --ids lora,hubble-tension
python -m evals.run --rescore evals/results/<file>.json   # new labels, no new run
```

Results go to `evals/results/` as JSON and Markdown. Two questions run at a time
(`--concurrency`), because all runs share the same limits: 50 model requests a minute
and one arXiv request every 3 seconds. The summary counts runs hit by a rate limit.

Runs use temporary local storage and an in-memory library. They never touch
production, so they do not test Weaviate, S3 or DynamoDB.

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
or a drop while runs hit a rate limit. `--allow-missing-baseline` turns "no baseline"
into 0, for the first releases only.

The allowed drops are in `evals/gate.py`: 15 points for papers found, 10 for completed
runs and citations. They are starting values based on a simple noise model, not on
measurements. The gate catches a broken release, not a small loss: a true drop of 10
points usually passes. Run it on all questions, since a subset is noisier. Once you
have seen how much repeated runs differ, make the limits tighter.

## Before: the old critic

The old agent approved papers with a keyword rule. `python -m evals.old_critic` applies
an exact copy of that rule to the 119 known good papers, with their real abstracts.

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
