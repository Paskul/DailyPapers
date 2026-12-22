# Ranking: how candidates are scored, and how to measure it

Every candidate paper gets a score for every active topic, on the CPU, before any language model reads anything.
The best candidates are promoted to a full reading. This page says how the score is made, how to measure whether a
change to it helps, what the measurements on the bundled corpus show, and why the defaults are what they are.

**How the measurements were made.** All numbers on this page were measured by the developers in December 2026 on one
Apple-silicon Mac with 8 cores, with the default embedding model unless a row says otherwise. Two kinds of ground
truth appear: the invented graded corpus that ships with paperwatch, and three real pools collected live from arXiv,
OpenAlex and Semantic Scholar for three public topics: (1) evaluation of retrieval-augmented generation, (2)
calibration and uncertainty of large language models, (3) data-driven early prediction of lithium-ion battery
degradation. On the real pools, the papers near the top of several rankings (about 170 to 180 per pool) were graded
0 to 3 (3 = squarely on the question) from title and abstract by a second language model (Claude Sonnet) that saw
only the question and the paper. That grader gave the same grade 32 times and a grade one step apart 4 times when 36
papers were graded again in fresh sessions; it agreed within one grade with a developer's own title-only grades on
98 to 99 % of the papers of two pools. **No number on this page was measured with people as independent judges**, and
three topics say little about yours. You can grade a sample of your own candidates and measure the ranker against
that ("Your own grades" below).

## How a candidate is scored

For one candidate and one topic, the ranker (`paperwatch.pipeline.screening`) computes up to seven **signals**, each
between 0 and 1, more is better. A signal that does not apply is *unavailable* and left out, not counted as 0. The
text of a paper is its title and abstract (the title alone when there is no abstract).

| Signal | What it is | Default weight |
| --- | --- | ---: |
| `question_similarity` | embedding similarity between the paper and the topic's private question (or its phrases) | 0.25 |
| `seed_similarity` | mean embedding similarity to the three closest of the topic's seed papers | 0.5 |
| `phrase_match_fraction` | the share of the topic's approved phrases found word for word in the paper | 0 |
| `lexical_relevance` | BM25 of the paper against the words of the topic's question, phrases and seed titles, within the pool | 0.25 |
| `feedback_similarity` | closer to papers you marked relevant than to those you marked not relevant (`paperwatch feedback`) | 0.25 |
| `discovery_evidence` | found by several independent routes, by routes tied to the topic's seeds and phrases, or cited by many of the topic's best candidates | 0.1 |
| `citation_prior` | citation count against pool papers of similar age (papers older than a year) | 0.05 |

The embeddings come from the pinned `bge-base-en-v1.5` model. The first three signals and the feedback similarity
are stored with each score and recomputed only when the paper, the topic or the model change; the other three
depend on the day's pool and the catalog and are computed each time the pool is ranked. A pool-dependent signal
with the same value for every paper of the pool says nothing and is left out for that topic. The exact definitions
are in the screening package and in the setting comments of `[screening]`.

**The pool and the fused score.** A topic's pool is its candidates that are not yet promoted. Each signal is put
on a common scale within the pool (cosines bunch in a narrow band, BM25 has no fixed scale, the phrase share is mostly
0 or 1): by default (`normalization = "standard"`) its standard score ((value - pool mean) / pool standard deviation,
clipped to ±3; a paper without the signal counts as the mean), with `normalization = "percentile"` its percentile.
The five signals that read the paper's text are scaled within its text class: a candidate without an abstract
against the other title-only candidates, one with an abstract against the others with one (see "Candidates without
an abstract" below). `[screening] fusion` then makes one **fused score** per paper and topic, the score promotion orders by:

* `weighted`: the weighted mean of the available scaled signals (weights of unavailable signals are left out and the
  rest renormalized); under standard scores the fused score is that mean's percentile in the pool. Percentiles say
  only who is ahead; standard scores also say by how much. `paperwatch explain` prints the mean in words, e.g. "1.8
  standard deviations above the pool's mean";
* `rrf`: reciprocal rank fusion over the signals with a weight above 0 (weights only switch signals on or off);
* `learned` (the default): per topic, weights fitted on labels (the topic assessor's ratings of read papers, your
  verdicts, the seeds), used only once a topic has enough labels of both kinds and the fitted weights rank them at
  least as well as the defaults. Until then it is exactly `weighted`.

**Selection.** The model's rating of each short-listed abstract comes first ("Abstract triage" below), and the fused
score orders papers of one rating. The day's reading slots are divided between topics by priority; each topic takes
its best papers in turns, and spare slots go to the best remaining papers by their best topic. A candidate whose
similarity (cosine of the screening embeddings) to a paper already read, promoted or chosen in the run reaches
`duplicate_similarity` (default 0.98) is a near-duplicate and is skipped; nothing else trades the order for
dissimilarity. `paperwatch explain PAPER` prints every signal, weight and percentile of a paper, its abstract rating,
and why it was or was not promoted.

**New releases.** Up to `new_release_share` (default 0.33) of each topic's slots goes first to the topic's new releases
that the model rated at least 3, the best rated first. A new release is a paper first published at most seven days
before the run (the same definition as the reading queue's first priority class,
`core.publication_dates.classify_release`; a paper without a date is not one). Reserved slots that find no such paper
go to the topic's other papers; the near-duplicate rule applies to these picks too, and the topic's share and the
day's limit are never exceeded. They are promoted with the reason `new_release`. Share 0 selects exactly as without it.

**Possible copies are not ranked.** A candidate that may be the same work (an unresolved possible match, or one
resolved as `same_work`) as a seed or example paper, or as a paper already promoted, queued or read, is left out of
the pools altogether: it is not ranked, not promoted, not a label of the learned fusion and not a redundancy anchor.
Of two candidates that may be the same work, only the first chosen (the better-ranked) is promoted. Pairs resolved
as `different_works` are ignored. `paperwatch explain` says "Not ranked: possible copy of PAPER (promoted)",
`status` counts them, and so does the run summary. The one place that decides which papers are kept out, and why,
is `storage/promotion_exclusions.py: load_unpromotable_papers`.

## Measuring the ranker: `paperwatch evaluate ranking`

The benchmark ranks with the production code: the same screening function `collect` calls computes the signals, the
same gathering step computes the pool-dependent signals and percentiles, and each configuration is ordered by the
same fusion and the same near-duplicate rule promotion uses. Only `pipeline/evaluation/ranking_scoring_adapter.py`
touches that code (a test checks this). It needs no model server and no network access.

```
paperwatch evaluate ranking                          # the graded corpus that ships with paperwatch
paperwatch evaluate ranking --corpus FILE            # a graded corpus of your own
paperwatch evaluate ranking --labels FILE.csv        # your own yes/no grades of this database's candidates
paperwatch evaluate ranking --held-out-seeds         # this database's own seeds and the assessor's ratings
        [--fusion NAME ...] [--k 10 --k 30] [--folds 4] [--json] [--no-record]
```

Each run is stored in the database (`ranking_evaluation_runs`, `ranking_evaluation_scores`), keyed by the settings
fingerprint, the embedder identity and the label source. The next run on the same labels and embedder prints its change
against the latest stored one, so before and after a change to the ranker is two commands. `--no-record` keeps a run out
of the history. `--json` prints the full result, with every metric of every topic, for scripts.

### The configurations (rows)

The rows come from the ranker's own lists (`RANKING_SIGNALS` and `FUSION_MODES` in `paperwatch.core.ranking_signals`,
and the weight setting of each signal in `WEIGHT_SETTING_BY_SIGNAL`); the benchmark names none of them.

| Row | What it measures |
| --- | --- |
| `configured` | the ranker exactly as `[screening]` configures it: the headline row |
| `fusion:<mode>` | every signal, fused by that mode |
| `only:<signal>` | that signal alone (its weight 1, the others 0) |
| `without:<signal>` | the configured ranker without that signal (its weight 0), for each signal in use |
| `triage:oracle` | with `--oracle-triage` only: the configured ranker, then its first 90 places reordered by the grades as abstract ratings (minimum 2) |

The near-duplicate rule reorders only the top of the list (as many places as the deepest cutoff); the rest stays in
score order.

### The metrics (columns)

For each topic the ranker orders the pool and the order is compared with the labels. All numbers are means over topics,
so a topic with few relevant papers counts as much as one with many.

| Column | Meaning |
| --- | --- |
| `recall@k` | the share of the relevant papers that are in the top k |
| `MRR` | the mean of 1 / (rank of the first relevant paper): 1.0 means a relevant paper is always first |
| `nDCG@k` | how close the top k is to the best possible order, where a paper's grade is its gain and lower ranks count less |

With your own grades, `pairs in order` comes first: of every paper you would read and every paper you would not (same
topic), how often the first stands above the second. It is a count, so the topics are added up.

`--json` also has `precision@k`, `map` (mean average precision) and `first_relevant_rank`. Ties between papers with the
same score are broken by a hash of the paper's stable name, never by the order they were stored in, so a ranker that
cannot tell papers apart is not rewarded for the corpus's file order.

Below the table the command prints the metrics per topic for the configured ranker and nDCG@k per topic and
configuration. A topic without a relevant paper is left out and named under the table.

### The four kinds of ground truth

1. **The graded corpus** (`src/paperwatch/demo/corpus.json`): 72 invented papers on three topics, each with an intended
   relevance from 0 to 4 per topic, four seed papers per topic and citations between papers. It is loaded into a scratch
   database that is deleted afterwards. "Relevant" means grade 3 or 4; the grades themselves are the gains of nDCG.
   The seed papers are not candidates. A corpus may also give a paper a `citation_count` and `sightings` (routes that
   found it: citing or related to a corpus paper, recommended for a topic, a category feed, a phrase search); they are
   recorded as a collector would record them, so the citation prior and the discovery evidence can be measured. The
   bundled corpus has neither: its relevant papers are written to cite the seeds, so routes derived from its
   references would hand the ranker the answer.
2. **Held-out seeds** (`--held-out-seeds`): for each topic with at least four seed papers, the seeds are split into
   folds (a stable split by hash, four folds by default). In each fold the topic's profile is built from the other seeds,
   and the hidden seeds are ranked among every stored candidate; they are the only relevant papers. This needs no labels
   and works on any installation, but every other paper counts as not relevant, even when it is, so the numbers are
   lower than the ranker's real quality. Use it to compare configurations, not as an absolute score.
3. **Assessor ratings** (with `--held-out-seeds`): the topic assessor's 0-100 rating of each paper that was read, against
   the order the ranker gives those papers from their stored signals. A rating counts as relevant from
   `report.minimum_reading_priority`. The papers were read because the screening ranked them high, so this says whether
   the order inside the shortlist agrees with the assessor, not whether screening finds the good papers. A topic needs
   ten rated papers. The learned fusion is not fitted here (its labels would be these very ratings), so its row
   equals the weighted one.
4. **Your own grades** (`--labels FILE.csv`): the only ground truth here that is your judgement; see below.

The held-out and rating runs work on an in-memory copy of your database, and the grades are only compared with it:
nothing is written to it except the stored run.

### Your own grades

```
paperwatch label-sample labels.csv                   # a shuffled sample without scores (at least 40 papers)
paperwatch evaluate ranking --labels labels.csv      # after you filled in would_read
```

Write yes or no in `would_read` (y/n, 1/0 and true/false count too, in any case) and leave it empty for a paper you
did not grade; `reason` is for you. Any spreadsheet program may save the sheet: commas, semicolons or tabs, more
columns, empty rows. A wrong answer stops the command and is named by its row; a topic or paper this database does
not know is counted and named, and the rest is measured. The sheet holds your private topic questions; the output
names topics by key only.

The papers are ranked inside the whole pool of their topic (every paper screened for it, from the stored signals, with
the learned fusion fitted as promotion fits it), then only the graded ones are compared: a paper you did not grade
says nothing. The output shows

* the model's abstract rating beside your grades: how many of your yes and of your no papers it rated 4, 3, 2, 1 and
  0, and in how many pairs it rated your yes above your no;
* `pairs in order` for every configuration, over all topics and per topic, with the number an order by chance would
  reach;
* recall, MRR and nDCG at k only for a topic with more than k graded papers. With fewer you get the counts alone.

What it can tell: whether the order, or the rating, separates what you would read from what you would not, and whether
a change of the settings helps by your judgement. What it cannot tell: the sample is drawn from three bands of each
topic (promoted, just below, the rest), so the numbers are not the share of promoted papers you would read, and say
nothing about good papers nobody collected. Forty grades over several topics are few: a difference of a few pairs is
chance.

**Your grades only measure; they never train the ranking.** They are not written to the database (a stored run keeps
the counts and a hash of the grades, so the next run prints its change only against the same grades). The Relevant /
Not relevant verdicts (`paperwatch feedback`) do train it. A graded paper that also has a verdict for the topic, or
is an example paper, is therefore left out of the measurement, and the output says how many were.

## Results on the graded corpus, and how the defaults were chosen

Three rankers, each measured with both embedders on the bundled corpus (three topics):

* **old**: the earlier three-signal ranker (question / seed / phrase 0.5 / 0.3 / 0.2, weighted, no diversity);
* **first**: the first seven-signal defaults (0.35 / 0.4 / 0 / lexical 0.25, feedback 0.3, discovery 0.1, citations
  0.05; learned fusion; diversity 0.3);
* **tuned**: today's default weights (0.25 / 0.5 / 0 / lexical 0.25, feedback 0.25, discovery 0.1, citations 0.05;
  learned fusion) with diversity 0.3, the default when these were measured. Diversity, a step that traded the fused
  score for dissimilarity to the papers already chosen, is gone: on real pools of thousands of candidates it pushed
  the best papers out ("Selection on large pools" below).

The `configured` row of each:

| Embedder | Ranker | recall@10 | recall@30 | MRR | nDCG@10 | nDCG@30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bge-base-en-v1.5 (the real model) | old | 0.681 | 1.000 | 0.389 | 0.747 | 0.852 |
| | first | 0.764 | 1.000 | 0.667 | 0.815 | 0.891 |
| | **tuned** | **0.843** | **1.000** | **0.833** | **0.847** | **0.897** |
| hashing test embedder | old | 0.606 | 0.847 | 0.833 | 0.681 | 0.778 |
| | first | 0.690 | 0.926 | 0.833 | 0.718 | 0.833 |
| | **tuned** | **0.731** | **0.926** | **1.000** | **0.747** | **0.850** |

nDCG@10 per topic:

| Embedder | Ranker | rag-evaluation | model-uncertainty | battery-health |
| --- | --- | ---: | ---: | ---: |
| bge-base-en-v1.5 | old | 0.752 | 0.761 | 0.729 |
| | first | 0.867 | 0.808 | 0.770 |
| | tuned | 0.869 | 0.831 | 0.841 |
| hashing | old | 0.556 | 0.664 | 0.823 |
| | first | 0.699 | 0.653 | 0.804 |
| | tuned | 0.726 | 0.664 | 0.852 |

Fusion and diversity at the tuned weights (`evaluate ranking` has no `+diversity` rows any more):

| Embedder | Row | recall@10 | recall@30 | MRR | nDCG@10 | nDCG@30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bge-base-en-v1.5 | `fusion:weighted` (= `fusion:learned`) | 0.806 | 1.000 | 0.833 | 0.850 | 0.905 |
| | `fusion:weighted+diversity` (0.3) | 0.843 | 1.000 | 0.833 | 0.847 | 0.897 |
| | `fusion:rrf` | 0.806 | 1.000 | 0.667 | 0.830 | 0.889 |
| | `fusion:rrf+diversity` | 0.764 | 1.000 | 0.667 | 0.823 | 0.889 |
| hashing | `fusion:weighted` (= `fusion:learned`) | 0.690 | 0.889 | 1.000 | 0.733 | 0.838 |
| | `fusion:weighted+diversity` (0.3) | 0.731 | 0.926 | 1.000 | 0.747 | 0.850 |
| | `fusion:rrf` | 0.727 | 0.926 | 0.833 | 0.757 | 0.845 |
| | `fusion:rrf+diversity` | 0.769 | 0.926 | 0.833 | 0.777 | 0.848 |

Single signals with the real model (nDCG@10): seed similarity 0.791, lexical relevance 0.776, question similarity
0.732, phrase share 0.406. Feedback, discovery evidence and citations are unavailable on this corpus (no verdicts, one
route, no citation counts), so their `only:` rows rank by the tie-break alone and their `without:` rows equal
`configured`.

On held-out seeds of the same corpus (`configured` row, nDCG@10 / MRR): real model old 0.250 / 0.149, first 0.405 /
0.289, tuned 0.397 / 0.279; hashing old 0.246 / 0.208, first 0.319 / 0.282, tuned 0.333 / 0.308. Tuned and first are
level there; both are far ahead of the old ranker.

**How the defaults were chosen.** The text weights were swept on a grid (question 0.2-0.5, seed 0.2-0.6, phrase 0 or
0.1, lexical 0-0.6, weighted and rrf, diversity 0-0.3) with both embedders. A setting had to raise nDCG@10 over the
first defaults on at least two of the three topics with both embedders and lower it on none. About thirty settings
pass. They form a broad plateau around "seed weighs about twice the question, lexical about as much as the
question". The round point 0.25 / 0.5 / 0.25 is in it. It is better than the first defaults on all three topics
with both embedders.
* The phrase share stays off: at 0.1 it lowered MRR with the real model (0.833 to 0.556).
* `rrf` helps with the hashing embedder but costs MRR and nDCG@10 with the real model, so it is not the default.
* `learned` ranks exactly like `weighted` here, because four seeds per topic are far below its evidence gate. It
  stays the default because it changes nothing until a topic has enough labels, and then only if the fitted weights
  rank those labels at least as well.
* Diversity 0.3 against none, at the tuned weights:
  * With the real model it raises recall@10 (0.806 to 0.843) and costs 0.003 nDCG@10 (rag-evaluation -0.023,
    model-uncertainty +0.016, battery-health -0.002).
  * With the hashing embedder it raises every headline metric.
  * Lower levels (0.1-0.25) cost more nDCG@10 with the real model than 0.3 does.
  * It was kept at 0.3 on these numbers. The corpus has no near-duplicates, which is the case diversity existed for,
    so they show its cost, not its benefit. The real pools later showed the cost to be large, and a near-duplicate
    rule replaced it ("Selection on large pools").
* Feedback, discovery evidence and citations keep modest weights the corpus cannot test. Feedback is your own
  judgement and weighs as much as the question. The other two are weak priors, kept low against popularity bias.

### Normalization: percentiles or standard scores

`normalization` (default `"standard"` since the second real pool below; `"percentile"` before) was measured with the
tuned weights. `configured` row:

| Embedder | Normalization | recall@10 | recall@30 | MRR | nDCG@10 | nDCG@30 | nDCG@10 per topic (rag / uncertainty / battery) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| bge-base-en-v1.5 | percentile | 0.843 | 1.000 | 0.833 | 0.847 | 0.897 | 0.869 / 0.831 / 0.841 |
| | standard | 0.806 | 1.000 | 0.667 | 0.832 | 0.889 | 0.844 / 0.812 / 0.841 |
| hashing | percentile | 0.731 | 0.926 | 1.000 | 0.747 | 0.850 | 0.726 / 0.664 / 0.852 |
| | standard | 0.769 | 0.926 | 1.000 | 0.797 | 0.864 | 0.773 / 0.704 / 0.914 |

With the hashing embedder standard scores win on every topic; with the real model they lose on two topics and tie
on the third. The weights were checked again under standard scores (question 0.25 or 0.5, seed 0.25-1, phrase 0,
0.1 or 0.25, lexical 0.25 or 0.5): no setting avoids that loss with the real model, and the tuned weights are the
best of them. By the rule the weights were chosen with (lower nDCG@10 on no topic, with either embedder), standard
scores would not become the default on this corpus alone. The two real pools below decided it the other way.

The phrase share behaves differently under standard scores. At weight 0.1 it costs less with the real model
(nDCG@10 0.832 to 0.820, MRR 0.667 to 0.611) than under percentiles (0.847 to 0.804, MRR 0.833 to 0.556), because
a phrase match is one standard score among several rather than a jump from the bottom to the top half of the pool.
It still costs on the corpus, so it stays at 0.

### What these numbers can and cannot show

They can show regressions and relative differences between configurations on the same corpus and embedder: a signal
that stops working, a fusion that reorders the top badly, a change that helps one topic and hurts another.

They cannot show how good the ranker is on your papers.
* Three topics with about eight highly relevant papers each mean one paper moving changes a number by a few hundredths.
  The differences between the settings on the plateau are of that size, so the tuned weights are a sound choice,
  not a proven optimum.
* The papers and abstracts are invented and written around their topics' vocabulary, which favours word-based
  signals (BM25 and the hashing embedder) more than real abstracts would.
* The corpus says nothing about feedback, discovery routes, citations or near-duplicates.
* Numbers measured with different embedders do not compare: the stored run carries the embedder identity, and the
  command prints the change only against runs with the same one.

Confirm a change with `--held-out-seeds` on your own database, and over time with the assessor-rating rows.

## A measurement on a real pool

The graded corpus is invented. To see the ranker on real papers, the first real pool was graded at an earlier
stage of its collection:

* one topic (evaluating retrieval-augmented generation), with its question, phrases and four example papers;
* 4,189 real candidates collected for it by the normal routes (the pool later grew to 5,687);
* the top lists of several settings pooled into 125 papers, graded 0-3 from their titles by one developer (3 = about how
  to evaluate such systems; 2 = benchmarks and domain evaluations; 1 = the technique in general; 0 = off topic, not
  a paper, or a copy of an example paper). A paper outside the 125 counts as 0.

Each setting ran the production path offline (`collect --skip-searches` on a copy of the trial's database; to repeat it
offline, also set `[collection] daily_source_text_budget = 0`) and the top 30 by fused score were scored. The grades
and titles are not part of the repository; only the numbers are.

Before possible copies were kept out and before `normalization` existed:

| Setting | nDCG@10 | nDCG@30 | grade 3 in top 30 | grade ≥ 2 in top 30 |
| --- | ---: | ---: | ---: | ---: |
| tuned defaults | 0.579 | 0.592 | 14 | 21 |
| old ranker (0.5 / 0.3 / 0.2, no diversity) | 0.715 | 0.606 | 12 | 19 |
| question 0.25 + seed 0.5 only | 0.807 | 0.604 | 12 | 17 |
| tuned defaults, fusion rrf | 0.667 | 0.588 | 12 | 20 |
| tuned defaults without lexical | 0.509 | 0.521 | 11 | 17 |
| tuned defaults without discovery, citations | 0.577 | 0.573 | 13 | 20 |

With possible copies kept out, both normalizations (top 30; "grade 0" counts papers graded 0 or ungraded):

| Setting | percentile nDCG@10 | nDCG@30 | grade 3 | grade ≥ 2 | grade 0 | standard nDCG@10 | nDCG@30 | grade 3 | grade ≥ 2 | grade 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuned defaults | 0.647 | 0.639 | 15 | 22 | 2 | **0.731** | **0.703** | **17** | **25** | **0** |
| old ranker | 0.715 | 0.610 | 12 | 19 | 2 | 0.750 | 0.585 | 11 | 20 | 2 |
| question 0.25 + seed 0.5 only | 0.830 | 0.617 | 12 | 17 | 1 | 0.773 | 0.584 | 12 | 17 | 1 |
| tuned defaults, fusion rrf | 0.734 | 0.622 | 12 | 21 | 1 | 0.734 | 0.622 | 12 | 21 | 1 |
| without lexical | 0.615 | 0.550 | 11 | 17 | 1 | 0.680 | 0.564 | 10 | 18 | 0 |
| without discovery, citations | 0.648 | 0.604 | 14 | 21 | 1 | 0.601 | 0.580 | 13 | 20 | 1 |
| phrase share 0.1 | 0.718 | 0.661 | 15 | 22 | 2 | 0.751 | 0.735 | 18 | 26 | 0 |
| phrase share 0.25 | 0.740 | 0.689 | 16 | 22 | 2 | 0.789 | 0.757 | 18 | 26 | 0 |
| seed 0.75 | 0.594 | 0.623 | 14 | 21 | 1 | 0.670 | 0.666 | 15 | 23 | 0 |
| lexical 0.5 | 0.639 | 0.627 | 14 | 21 | 2 | 0.621 | 0.605 | 14 | 22 | 4 |

Keeping possible copies out alone moved the tuned defaults from 0.579 / 0.592 to 0.647 / 0.639: the earlier ranker
put a copy of one of the topic's example papers second. The "lexical 0.5, standard" row has three ungraded papers in
its top 30; graded by title as the others were (1, 2 and 1), its nDCG@30 is 0.621 instead of 0.605.

What it can show:

* On this pool standard scores rank the tuned defaults clearly better than percentiles: more grade-3 papers, no
  off-topic paper in the top 30. The same holds for most weight changes around the defaults.
* Keeping possible copies out matters on real data: copies of example papers rank high, because they are close to
  the seeds by construction.
* BM25 lexical relevance helps here too (without it every number drops); discovery evidence and citations help a
  little under percentiles and are level under standard scores.
* The phrase share, which the corpus says to leave at 0, helps on this pool. The topic's phrases were chosen by the
  person who graded the pool, so this may say as much about the grading as about the signal.

What it cannot show:

* It is one topic, one developer's grades from titles only, and 125 graded papers out of 4,189. A paper moving in or out
  of the top 10 changes nDCG@10 by several hundredths; the differences between neighbouring settings are of that size.
* The pool was built from the top lists of earlier settings, so a setting that finds good papers nobody pooled is
  scored as if they were off topic.

### A second real pool, and why standard scores are the default

A second trial (one made-up topic on confidence calibration of language models, 8 example papers, 2,813 candidates
collected by the normal routes, 102 pooled papers graded 0-3 by title by the same developer) is a dense topic: 65 of
the 102 are grade 3. Best 30 by fused score:

| Pool | Setting | nDCG@10 | nDCG@30 | grade 3 in top 30 | grade ≥ 2 in top 30 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 (RAG evaluation, 4,189 candidates, 128 graded) | tuned defaults, percentile | 0.647 | 0.639 | 15 | 22 |
| | tuned defaults, standard | **0.731** | **0.703** | **17** | **25** |
| 2 (calibration, 2,813 candidates, 102 graded) | tuned defaults, percentile | 0.915 | 0.856 | 21 | 29 |
| | tuned defaults, standard | **1.000** | 0.927 | 25 | **30** |
| | old ranker (question 0.25, seed 0.5, phrase 0.25, percentile, no diversity) | 1.000 | 0.914 | 24 | 30 |
| | question 0.25 and seed 0.5 only | 0.958 | **0.960** | **28** | 29 |

On both real pools standard scores rank the tuned defaults clearly better than percentiles. On the bundled corpus they
are slightly behind with the real embedding model (nDCG@10 0.832 against 0.847) and ahead with the hashing embedder
(0.797 against 0.747); its pools have 72 papers, where a percentile step is coarse and the flattening of percentiles at
the top of a large pool, which standard scores avoid, cannot occur. Two real pools of thousands of candidates outweigh
one synthetic pool of 72, so `normalization = "standard"` is the default; `"percentile"` stays an option. The third
pool, graded by the second model, points the same way: of its best 30 by fused score, 25 are grade 3 under standard
scores and 22 under percentiles.

What the two pools do not settle: the seven-signal default weights are not clearly better than the two text
similarities alone (pool 2: nDCG@30 0.927 against 0.960 for question and seed similarity only; pool 1: 0.703 against
0.617 at 30, but 0.731 against 0.830 at 10). Which weights are best differs by topic. That is the case the learned
fusion is for once a topic has labels, and the abstract triage ratings below are such labels. The default weights were
not retuned on these two pools.

The promoted set is worse than the best 30 in both pools, and the difference is the reserved shares: on pool 2 under
standard scores the best 30 by fused score reach nDCG@30 0.927 with no paper of grade 0 or 1, the promoted set (8 new
releases and 3 near-cutoff picks among the 30) 0.836 with 4 of them. This is the measured case for rating new releases
and the exploration sample before they get a slot (abstract triage, below).

### Selection on large pools: grades from abstracts

Both pools were graded again from title and abstract (the second model described at the top, 0-3, the scale above) for every paper in the best 90
of the percentile and the standard list and for every promoted paper: pool 1 124 papers, pool 2 135. Agreement with
the title grades on the papers both graded: pool 1 quadratic weighted kappa 0.71, within one grade 99 %; pool 2 0.81
and 98 %. The abstract grader is about one grade more generous. Promoted set of 30, standard normalization, nDCG@30
/ papers of grade 3 / papers of grade 0 or 1:

| | pool 1 | pool 2 |
|---|---|---|
| as built before (diversity 0.3, new-release share, near-cutoff picks) | 0.700 / 15 / 7 | 0.859 / 21 / 3 |
| diversity 0 | 0.747 / 17 / 4 | 0.909 / 24 / 2 |
| best 30 by fused score (no rule added) | 0.839 / 21 / 1 | 0.960 / 27 / 0 |
| diversity 0, near-duplicates at 0.98, new releases only from the best 2 x the share | 0.839 / 21 / 1 | 0.960 / 27 / 0 |
| the same with near-duplicates at 0.97 | 0.825 / 20 / 1 | 0.960 / 27 / 0 |
| today's selection: rated abstracts first, a perfect rater (the grades as ratings) | 1.000 / 30 / 0 | 1.000 / 30 / 0 |

The rows above the last chose without rated abstracts. Diversity, the near-cutoff picks and the rank window for new
releases are gone with that way of choosing.

Why diversity did that (pool 1, 5,669 candidates): the selection value weighed the pool percentile, which is flat at
the top of a large pool (rank 1 0.9999, rank 131 about 0.977), against the redundancy of on-topic papers with each
other, 0.78 to 0.93. The redundancy decided: the topic-share step took ranks 5 to 131 and skipped ranks 1 to 4, 6 to
8, 11 and 12, and the near-cutoff step then picked ranks 1 to 3. The new-release share took papers from ranks 93 to
231 (four of the six graded ones grade 1). On the 72-paper corpus pools one rank is 1.4 percentile points, which is
why the corpus benchmark did not show it.

Where near-duplicates sit (cosine of the screening embeddings, bge-base): records of the same text at 0.996 and above
in both pools; the 100 best papers of a topic pairwise up to 0.950 (pool 2) and 0.974 (pool 1, 4 pairs at or above
0.97, none at 0.98). At 0.97 one grade-3 paper of pool 1 was skipped as a copy of a different paper (the row above),
so the default is 0.98. Possible matches with different abstract text (0.75 to 0.90) cannot be told from on-topic
papers by similarity; the possible-match rule (titles, identifiers) keeps those out.

The ceiling for triage, from the same grades: the best 90 by fused score hold 46 grade-3 papers in pool 1 and 62 in
pool 2, against 15 and 21 grade-3 papers in the promoted sets as built before. A perfect rater fills all 30 slots
with grade-3 papers on both topics (last row). After one such round the ratings also become labels of the learned
fusion, which then took over on both pools (pool 1: 50 relevant and 32 not relevant labels, cross-validated ROC AUC
0.818 against 0.811; pool 2: 63 and 10, 0.967 against 0.967); the best 30 by fused score moved from 0.839 to 0.822 on
pool 1 (21 grade-3 papers before and after) and stayed at 0.960 on pool 2. A rater that misjudges a third of the
abstracts by one step (seeded noise) still filled the 30 slots with grade-3 papers on both pools, because more
papers were rated 4 than there are slots.

How these were measured: the pools in the current schema with nothing promoted (copied rows of the trial homes),
`collect --skip-searches`, the triage prompts exported and answered from the grade file (grade 3 as rating 4, 2 as
2, 1 as 1, 0 as 0; the 5 and 6 short-listed papers without a grade, all from the exploration sample, as 1), the
answers passed through the role's own checks, and `collect --skip-searches` again. Promoted sets are scored with the
same script as above (a second record of a title counts 0).

## Candidates without an abstract

Some publishers release no abstract, so a third of a non-CS pool can be known by its title only (pool 3: 744 of
2,272 candidates; pool 1 542 of 5,683; pool 2 154 of 2,813). A title scores lower than a title and abstract on every
text signal, whatever the paper is about. Mean question similarity / seed similarity / lexical relevance, with an
abstract against title only: pool 1 0.642 / 0.776 / 0.368 against 0.559 / 0.688 / 0.096; pool 2 0.579 / 0.738 /
0.322 against 0.500 / 0.655 / 0.067; pool 3 0.699 / 0.784 / 0.393 against 0.641 / 0.784 / 0.148. Scaled against the
whole pool, the first title-only candidate ranked 989th (pool 1), 522nd (pool 2) and 312th (pool 3), however
relevant it was.

**The rule.** The five signals that read the text (question similarity, seed similarity, phrase match, lexical
relevance, feedback similarity) are scaled within the candidate's text class, in both normalizations: a title-only
candidate's percentile, or its standard score, is taken against the other title-only candidates of the pool, a
candidate with an abstract against the others with one. Discovery evidence and the citation prior do not read the
text and keep the whole pool as their reference. Labelled papers outside the pool (the learned fusion's) are placed
against the reference of their own class. Reciprocal rank fusion ranks the class-relative percentiles. The fused
score is still one percentile over the whole pool, so the classes compete for the same slots. A title-only
candidate is ranked as "near the top of what a title alone can show", which is the claim `paperwatch explain`, the
stored explanation and the dashboard's paper view state in words.

**The class-size threshold** (`MINIMUM_TEXT_CLASS_SIZE`, 30). A class with fewer than 30 values of a signal, or
with all values equal, is scaled against the whole pool as before. Measured on pool 3 (744 title-only candidates, 400
random draws of n of them): the standard score the pool's best title-only value would get spans, 5th to 95th
percentile, question similarity 1.70..4.17 at n = 10, 1.79..3.26 at 20, 1.83..3.08 at 30, 1.92..2.80 at 50 (2.21 on
all 744); seed similarity 1.57..4.32, 1.65..3.11, 1.78..2.90, 1.81..2.59 (2.09); lexical relevance 2.49..6.21,
2.90..5.37, 2.92..4.82, 3.05..4.54 (3.64). From 10 to 30 the spread halves; past 30 it narrows slowly. Below 30 a
small class would hand its best member a standard score clipped at 3 on noise, so the pool reference is the safer
choice there.

**The raw-score floor.** `minimum_unnormalized_score` (off by default) compares raw scores, which are lower for
every title-only candidate. Applied unchanged, a floor at the median raw score of the candidates with an abstract
removes 88 % (pool 1), 92 % (pool 2) and 69 % (pool 3) of the title-only candidates. The floor now compares a
title-only candidate's raw score mapped onto the with-abstract class by quantile (its rank among title-only raw
scores, read off the with-abstract distribution), so the floor removes the same share of each class: 25 / 50 / 75 %
at the 25th / 50th / 75th percentile, on all three pools. If either class has fewer than 30 scored candidates, raw
scores apply unchanged, and the run summary counts the title-only candidates below the floor, so the removal is never
silent.

**Not read, noted.** A title alone is not text a reading can use. A title-only candidate takes a reading slot only
if text can be read for it: an extracted full text; with the extractor ready, a file waiting for extraction or a
matching file in the local sources folder; or an arXiv edition while downloads are allowed (and fewer than three
attempts failed). Otherwise the selection notes it where it reaches it (rating first, the usual near-duplicate and
new-release rules), the note takes no slot, and the selection goes on to the next candidate. At most
`[screening] title_only_notes_per_topic` (5) notes per topic and day; candidates reached beyond that
are skipped and stay in the pool; 0 turns notes off (every such candidate is skipped). A noted paper leaves the pool
and comes back as an ordinary candidate when an abstract or a readable text arrives. The reading queue refuses any
reading whose only passage is the title, whichever path asks; a promoted title-only paper waits for its full text
without a job and is noted (`text_did_not_arrive`) when the text does not come within
`source_text_maximum_hold_hours`; a title-only reading queued by an earlier version is noted at the worker without a
model call. The report lists the notes per topic after the read papers, under "Relevant by title, not read (no
abstract or open text)".

**Measured** on copies of the three pools, offline, by the fused order alone (no rated abstracts), five simulated days
(each day's promotion and note times moved back one day before the next run). Day 1, the promoted set of 30 (nDCG@30 / grade 3 / grade 0 or 1):
pool 1 0.839 / 21 / 1, pool 2 0.960 / 27 / 0, the same as the best 30 readable candidates before this change; pool
3 0.916 / 25 / 0 (best 30 by fused score 0.918). No title-only paper was promoted on any day (no pool had a text to
read for one). The first title-only candidate now ranks 6th (pool 1), 1st (pool 2) and 19th (pool 3); the best 150
hold 23, 7 and 40 of them. Notes per day: pool 1 4, 4, 5, 5, 5; pool 2 3, 1, 0, 3, 0; pool 3 3, 5, 5, 5, 5. With the
cap reached, skipped candidates pile up in the pool (pool 3: 5, 10, 13, 14 waiting on days 2 to 5). Grades of the
noted papers (0-3, from the pools' grade files; a noted paper can only have been graded on its title): pool 3, 23
notes, 14 of grade 3 and 9 of grade 2; pool 1, 23 notes, 7 / 6 / 9 of grade 3 / 2 / 1 and one ungraded; pool 2, 7
notes, 1 / 4 / 2. The 30 notes of pools 1 and 2 were graded again from the title by the second model: 11 grade 3,
9 grade 2, 10 grade 1, none grade 0.

Fetching the missing abstracts from other providers was tried and is not done: for candidates without an abstract,
Semantic Scholar had one for 4 of 40 and Crossref for 4 of 37.

**Limits.** The rule assumes a title-only candidate near the top of its class is about as likely to be relevant as
a candidate with an abstract at the same place; on pool 1 a third of the notes were grade 1, so this holds less well
where titles are vague. A class is decided per pool, not per signal source; papers with a very short abstract count
as having one. A title-only candidate is rated from its title (never above 2), so it is reached only
after the papers rated 3 and 4 and few notes appear. Retention's raw-score rule still compares raw scores, so an old
title-only candidate that was never noted may be removed earlier than one with an abstract (a noted paper is kept).

## Abstract triage

Before anything is read in full, the model rates the abstracts of each topic's short list against the topic's
question (role `abstract_triage`, prompt version `abstract-triage-v2`):

    4 = answers the question directly, or is a method, measurement or dataset made for exactly this question
    3 = about the same problem, and likely to change what a reader of this topic concludes
    2 = on the wider subject; useful as background
    1 = touches the subject only in passing
    0 = unrelated

`collect` ranks the pools, promotes from the ratings that exist, then marks each topic's short list among the papers
still promotable: the best `shortlist_multiple` (3) x the topic's daily slots by fused score, new releases down to
`new_release_window` (3) short lists, and `exploration_per_topic` (5) papers a day sampled from just below the list.
One `abstract_triage` job per topic with unrated papers lets the worker rate them, as many abstracts per call as the
model's context and the role's output limit allow (at most `maximum_batch_size`, 40; 30 with 4,096 output tokens).
A paper is promoted only with a current rating of at least `minimum_rating` (2), the rating first; new releases take
their reserved share only when rated at least 3; the rated exploration sample shows what the short list misses; a slot
no well-rated paper fills stays empty. If short-listed papers wait unrated longer
than `max_wait_hours` (6), the topic's unrated papers follow the rated ones in fused order; a paper rated below the
minimum is never read. A rating counts only under the topic's current definition and the current prompt version.
The ratings are also labels of the learned fusion (3-4 relevant, 0-1 not, 2 none; weight 0.5, the weakest).

**The list keeps moving.** A paper rated below the minimum leaves the topic's short list, and the next best paper by
fused score takes its place, so the list works its way down the pool. So does a rated paper that is a near-duplicate
of one already read or chosen. A paper the model gave no usable answer for
three times leaves too, once the model has rated another paper of the topic since; while the model answers nothing,
the list stays as it is instead of using up the pool. A topic sends the model at most two short lists of papers a day
(60 for a topic with 10 daily slots), its new releases not counted; the next papers go the day after. Simulated for ten
days under the real schedule (3 topics, 3,068 candidates of which 332 deserve a 2 or higher, 30 slots a day): 300
papers promoted, 30 every day, from about 180 rated abstracts a day. While papers rated too low kept their places, the
same ten days promoted 109, and 10 of them came after the fourth day.

**Awaiting ratings.** The collect that searches (`collect --await-ratings`, what `run` and `run --once` start) does
not spend the reading slots of a topic whose new short list holds a paper that this collect sends to the model, nor the
spare slots; the other topics' shares are filled as usual. A topic in fallback never waits, and neither does a topic
whose short list is fully rated. The follow-up `collect --skip-searches` fills the open slots from all ratings, the
newcomers' included, best first, and fetches the full text of what it promotes; it runs as soon as the ratings arrive,
at the latest 60 minutes after the collect started. Ratings that arrive after the day's slots are used wait for the next
scheduled collect. Without the option, a collect promotes from the ratings that exist, so the papers it finds are read
after the next pass.

`paperwatch evaluate ranking --oracle-triage` adds a `triage:oracle` row: the configured ranker with its first 90
places reordered by the case's grades as ratings, the ceiling triage can reach. Hashing embedder: bundled corpus
nDCG@10/@30 0.734/0.855 for `configured`, 1.000/0.995 for `triage:oracle`; with 2,000 filler papers 0.464/0.672
and 1.000/0.986. The real pools with a perfect rater: the last table of "Selection on large pools".

**With a real small model as the rater.** Claude Haiku rated the short lists of the three real pools, one call per
short list, given exactly the role's prompt and schema through a test harness (12 calls; the host's checks accepted
every answer as given). The 30 promoted papers per pool, by grade (grade 3 / grade 2 / grade 1 or lower):

| Pool | with triage | best 30 by fused score alone |
| --- | --- | --- |
| 1 | 26 / 4 / 0 | 21 / 7 / 2 |
| 2 | 28 / 2 / 0 | 27 / 3 / 0 |
| 3 | 27 / 2 / 1 | 25 / 5 / 0 |

A rating of 4 matched grade 3 in 105 of 109 graded cases. A rating of 3 was mixed: 61 grade 3, 39 grade 2, 2 grade 1.
The grades come from the second model, not from people.

## Comparisons

A comparison is queued only for a review whose best topic score reaches `[report] minimum_reading_priority`, so the
daily comparison limit goes to papers the report shows. Its partner is the closest comparable review and need not
reach the threshold.

## What the searches reach

Ranking sees only what `collect` found. Per approved phrase:

* **Recent OpenAlex window**: publication dates from 14 days (`openalex_recent_window_days`) before the last sweep up
  to today, every 12 hours.
* **Late listings**: OpenAlex lists some works weeks after their publication date. Once a week the dates from 90 days
  (`openalex_late_window_days`) before the last such pass up to the recent window are searched again. Results come by
  relevance, not by when they were listed, so a pass reads the 10 most relevant pages (1,000 works) per phrase and no
  more. Cost for a topic with five phrases: at most 50 requests, $0.05 a week at $0.001 a search page. Without an
  OpenAlex key only first pages are served: 5 requests, $0.005.
* **Historical search**: arXiv and OpenAlex over 8 publication windows back to 1940, until the topic's
  `historical_candidates_per_topic` (8,000, shared between its phrases) is used up or the providers have no more.
* **Citing works** of seeds and well-rated readings: all of them once, then a weekly re-check that reads again the 90
  days before the newest one seen.

Not found: a work OpenAlex lists more than about 90 days after its publication date (unless the historical search has
not reached its window yet, or a citing or related route leads to it); a late-listed work beyond the 1,000 most
relevant of its phrase; and anything no phrase, category or followed paper leads to.

**The historical budget.** A run reads at most 6 pages per topic (`historical_pages_per_topic_per_run`), and every
(phrase, provider, window) search gets its first page before any gets its second. Five phrases make 80 such searches,
so 300 candidates per topic (the earlier default) cost about as many requests as 8,000 and kept a small part of what
they fetched. In an offline run with the fake providers (five phrases, more than enough results everywhere), 300 was
reached after 15 runs and 75 search requests, 8,000 after 17 runs and 85. A topic with one phrase has 16 searches, so
8,000 takes it to about 80 pages, 14 runs. Half the pages are OpenAlex searches, about $0.05 once, out of a free
key's $0.95 a day. A topic with five phrases adds at most about 500 candidates per run; at 425 abstracts in 30 s
([PERFORMANCE.md](PERFORMANCE.md)) that is about 35 s of embedding per run, under 10 minutes for all 8,000. With
8,000 already screened candidates, a `collect --skip-searches` took 0.7 s with the hashing embedder. What the
historical search found is kept for as long as the topic is active: candidate retention would otherwise delete
papers the finished search does not fetch again. The survey recall above was measured with a budget of 300.

## Core references

A live `collect` reads the OpenAlex reference lists of each topic's 100 best-ranked candidates (by fused score) and
adds, before screening, the works at least 3 of them cite (or at least 2 of its seeds, with seed lookups on). It
reads two requests per 100 parents, looks up at most 200 works per topic and run and 1,000 in all, never one twice,
and is switched off with `[discovery] core_references_enabled = false`. What it sends is in
[SECURITY.md](../SECURITY.md), "What providers learn". The count is also ranking evidence, for every pool paper, new
or old:

* M = the topic's candidate parents with a stored reference list, k = how many of them cite the paper. Seeds are
  not counted in M or k.
* Strength = 0.5 x min(1, k / (M / 4)), and 0 when k < 2 or M < 10. Cited by a quarter of the best candidates is
  full strength; 0.5 is the strength of "cites one of the topic's seed papers", the cap.
* It is one more topic link of `discovery_evidence`: 1 - 0.75^(families - 1) x (1 - link strengths), multiplied.
  The signal keeps its weight (0.1) and its standard score, so the text signals decide and a much-cited generic
  work (a benchmark, a model report) is not carried by its count alone.
* The definition is versioned (`discovery-evidence-v2`) in the learned fusion's label fingerprint, so a stored fit
  is refitted once after the change.
* `reference_list_fetches` (paper, OpenAlex work id, cited-id count, status, answers without the work, fetched_at):
  whose list is stored. A parent an answer left out is asked for again on later runs (at most 100 such parents per
  run) and is stored as having no provider record after three answers without it. Deleted with its paper by
  retention.

**Replayed offline** on the three real pools from recorded OpenAlex answers, first day, by the fused order alone (the
promoted set of 30 as in "Candidates without an abstract"):

| Pool | works added | added works in the best 30 | promoted nDCG@30 before / after | best 30, existing candidates only, before / after |
| --- | ---: | ---: | --- | --- |
| 1 | 198 | 0 | 0.839 / 0.839 | 0.837 / 0.837 |
| 2 | 197 | 6 | 0.960 / 0.958 | 0.939 / 0.933 |
| 3 | 200 | 3 | 0.916 / 0.921 | 0.918 / 0.931 |

The nine added works in the best 30 were graded by the second model: eight grade 3, one grade 2 (two of them from
the title only). The last column shows that the changed discovery evidence alone leaves the order of the existing
candidates about as good. Generic much-cited works stayed low (MT-Bench at rank 3110 in pool 1). No constant was
tuned on these numbers.

**Recall against an independent yardstick.** The reference lists of two published surveys, one on each of the first
two topics (74 and 138 references), were graded from their titles by the second model on the same 0-3 scale. The
yardstick is how many of the graded references are in the first day's candidate pool, without and with the route:

| Topic | Grade | replayed from recorded answers | live, on a fresh home |
| --- | --- | --- | --- |
| 1 | 3 | 8 → 8 of 12 | 8 → 9 of 12 |
| 1 | 2 | 2 → 7 of 9 | 2 → 7 of 9 |
| 2 | 3 | 7 → 11 of 17 | 7 → 10 of 17 |
| 2 | 2 | 1 → 18 of 29 | 1 → 17 of 29 |

The live numbers come from one live `collect` per topic on a fresh home with the final code of the route; the route
added 198 and 197 works there. Two of the three grade-3 references still missing on topic 1 are web posts that no
provider lists. The third topic has no graded survey, so its recall is not measured. Those first live collects took
about 5 and 8 minutes for about 2,400 and 3,500 candidates, most of it embedding. Runs after the first were not
measured: the cap of 200 leaves some qualifying works for the next run.

## How long ranking takes

Promotion ranks every pool before it takes the database's write lock. Inside the lock it only re-reads the promoted
papers, ranks again if a concurrent run promoted one of the pool's papers meanwhile, stores the scores, chooses and
queues. Measured on the Mac named at the top, one topic, the hashing embedder, `daily_promotion_limit` 30, and
diversity 0.3 (the default at the time):

| Candidates in the pool | Lock held, ranking inside (before) | Lock held, ranking before it (now) | Whole promotion (now) |
| ---: | ---: | ---: | ---: |
| 2,000 | 0.16 s | 0.04 s | 0.17 s |
| 20,000 | 6.98 s | 0.45 s | 1.80 s |
| 100,000 | 40.5 s | 2.78 s | 10.0 s |

The whole promotion also became faster. Word counts for BM25 are made once per distinct word, and the screened-out
papers are marked in one statement. These give the same results as before. Scoring the candidates' text (`collect`'s screening, before promotion) is not included: it
depends on the embedding model and caches its scores.

The near-duplicate rule needs a paper's similarity to every paper already read, promoted or chosen. Computing it for
every candidate, one read paper at a time and inside the lock, took longer every month, and other writers give up
after 10 seconds. Now only the papers the selection reaches are compared (those rated well enough, best first), each
with all the others in one matrix product, and the vectors of the papers already read are loaded before the lock. The
choices are the same. Measured with three topics, random vectors of 768 numbers and 60 well-rated papers per topic:

| Candidates | Papers already read | Lock held, every candidate compared (before) | Lock held (now) |
| ---: | ---: | ---: | ---: |
| 15,000 | 1,500 | 5.4 s | 0.7 s |
| 45,000 | 4,500 | 42 s | 2.7 s |

Most of what is left is storing each candidate's scores.

## The regression guard

`tests/test_ranking_regression_guard.py` runs the benchmark on the graded corpus with the hashing embedder. It fails
when a headline metric of the `configured` row, or the nDCG@10 of the question, seed or lexical signal alone, falls
below a floor. Each floor is recorded next to the value measured when it was set. The failure message prints the
whole table and says how to compare before and after. A change that is better on the real model but lower here may
justify a lower floor: put the measurements in the commit message.

A second test runs the same benchmark on a large pool: the corpus plus 2,000 filler papers
(`pipeline/evaluation/filler_corpus.py`: word salad drawn deterministically from the corpus's own abstracts, graded 0
for every topic, never a new release). In a pool that large the fused scores at the top lie close together as in a
real pool of thousands, so a selection rule that reaches far down the ranking fails there even where it helps on the
72-paper pools: the former diversity step measured nDCG@30 0.118 on the large pool against 0.672 for the defaults.
The guard keeps floors for the `configured` row on both pools. One thing the large pool shows that the real pools did
not: there, standard scores rank worse than percentiles (nDCG@10 0.464 against 0.733), most likely because the corpus's
relevant papers stand so far above word-salad filler that the clip at 3 standard deviations ties them; real pools,
whose candidates come from topic searches, have no such gap. It is recorded, not acted on.
