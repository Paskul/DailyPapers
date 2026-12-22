# Performance

What a day of paperwatch costs, where the time goes, and how to measure your own setup. Two machines appear here: a
workstation with a local model, where one live day of reading was measured with real arXiv and OpenAlex papers on
one topic, and an Apple-silicon laptop, where screening and collection were measured. Numbers from an earlier
version are marked as such; the code has changed since, so treat them as orders of magnitude.

## The workstation and the model

| | |
| --- | --- |
| CPU | AMD Ryzen Threadripper PRO 3995WX, 64 cores / 128 threads |
| Memory | 251 GB |
| GPU | 2 × NVIDIA RTX A5000, 24 GB each |
| Model | Qwen3.8-27B, Q8_0 GGUF |
| Server | llama.cpp build 12373: `--ctx-size 262144 --parallel 1 --spec-type draft-mtp --spec-draft-n-max 5 --reasoning-effort medium --offline` |

## In short

- **The model is the bottleneck.** Reading one full-text paper took a median of **28 model-minutes** (7 to 209,
  over about 6 calls). If the model did nothing else, that is about 50 readings a day; the defaults allow 30
  screened papers plus up to 20 reference readings.
- **A third of the model's time went to rejected answers**: 2.95 of 9.4 hours were answers that failed the
  evidence checks or hit their token limit. The host corrects citations where that needs no guessing before it
  rejects an answer; how much of this waste that removes has not been measured.
- **Everything else is cheap by comparison.** On the workstation a collect run took 40 s to 3 min. On an 8-core
  laptop, embedding about 1,400 new abstracts takes about 3.5 minutes, and a first live collect of about 2,400 and
  3,500 candidates took about 5 and 8 minutes, most of it embedding. The report takes a few seconds plus the writer's
  model call.

## Model calls by role (workstation, earlier version)

Successful calls during one live day of about nine hours:

| Role | Calls | Mean | Max | Prompt tokens (mean) | Answer tokens (mean, reasoning included) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `section_reader` | 46 | 5.3 min | 10.6 min | 12,138 | 6,202 |
| `reviewer` | 18 | 5.5 min | 11.4 min | 8,012 | 7,421 |
| `topic_assessor` | 18 | 2.3 min | 3.1 min | 3,919 | 2,085 |

All outcomes: 83 accepted answers (6.4 h), 26 rejected (2.6 h), and 2 cut off at their token limit (0.4 h).

Model minutes per completed review:

| Text read | Reviews | Median | Range |
| --- | ---: | ---: | ---: |
| Full text | 15 | 28 min | 7 to 209 min |
| Partial text | 2 | 31 min | 27 to 35 min |
| Abstract only | 1 | 3 min | |

The long tail is rejected answers, each of which costs a whole extra call. The slowest reading (209 min) included six
rejected section answers and one timeout. A review's minutes count every call of its job.

The roles added since (abstract triage, comparisons, phrase suggestions, the report writer) were not timed on this
machine. Abstract triage reads about 30 to 40 abstracts per call and at most two short lists a day for each topic, plus
its new releases; for a topic with 10 daily slots that is an estimated 25,000 to 40,000 input and 4,000 to 7,000 output
tokens a day (see the README, "Choosing a model").

## Speculative decoding

The same machine and model, reading a real 48,000-character section:

| llama-server setting | Generation | Prompt processing | One section |
| --- | ---: | ---: | ---: |
| no speculative decoding | 9.5 tokens/s | 290 tokens/s | about 13 min |
| `--spec-type draft-mtp --spec-draft-n-max 5` | 22.7 tokens/s | 195 tokens/s | about 5 min |

Answers with reasoning run to thousands of tokens, so generation speed dominates: drafting with the model's MTP heads
more than doubled throughput even though prompt processing got slower. Drafting 8 tokens instead of 5 was slower,
adding n-gram drafting gave no gain, and a smaller context size did not change the speed.

## Screening (CPU)

The pinned BAAI/bge-base-en-v1.5 model on ONNX Runtime embeds every new candidate on the CPU. `paperwatch embedder
install` downloads it once (about 436 MB) and checks its hashes. `screening.embedding_threads = 0`, the default,
uses every core of the machine.

| Machine | Candidates | `screening.embedding_threads` | Time |
| --- | ---: | ---: | --- |
| Apple-silicon laptop, 8 cores | about 1,400, cold | 0 (every core) | about 3.5 min |
| Workstation (earlier version) | 455, cold | 8 | 60 s |
| | 455, cold | 16 | 30 s |
| | 455, cold | 32 | 19 s |
| | 455, embeddings cached | 16 | 0.3 s |
| | 1,618, cold | 16 | 114 s wall, about 1,800 s of CPU, 2.7 GB peak memory |

Embeddings are cached by the hash of their input text, so only new or changed candidates cost time; a normal day
embeds just that day's arrivals. The first collect of a new topic embeds thousands, so it is the slow one; `run
--once` and `status` show the progress with an estimate of the time left. On a machine that also runs the local
model server, set `embedding_threads` to leave the server some cores. numpy runs with one BLAS thread (set in
`paperwatch/__init__.py`); the embedding model's own threads do the work.

## Collection

On the workstation, collect runs took 84 s, 39 s, and 174 s. The longest stage was following references (136 s of
the third run). Collection time is set by the providers' spacing between requests (arXiv 3.5 s, OpenAlex's
semantic search, content downloads and Semantic Scholar 1.5 s), not by the CPU. Without an OpenAlex key, the
historical search reads only a few pages per topic and run; a free key gives it more room.

## Start-up

| | Time |
| --- | ---: |
| `paperwatch --help` | 0.07 s |
| `paperwatch status` | 0.3 s |
| `paperwatch dashboard --json` | 0.36 s |
| `paperwatch demo --no-dashboard` (the whole offline pipeline on 72 papers) | about 1 s |

Each command imports only its own code, so commands that don't need numpy, jsonschema, and httpx start fast. The
first three were measured on the workstation with an earlier version, the demo on the laptop.

## Measuring your own setup

- `paperwatch capacity --hours 24` shows, per role, call times and outcomes, minutes per review, and the estimated
  readings per day. It also shows llama.cpp's own timings: prompt and generation speed, the share of prompt tokens
  served from the server's cache, and how many drafted tokens were accepted.
- `paperwatch evaluate reading pairs.md` compares the two ways of reading a full text: the whole text in one call, or
  section by section, which is what a local model does by default (28 model-minutes a paper above). It reads ten papers
  both ways and writes the readings side by side for you to judge. What each way cost, which one was which, and the
  setting to change (`[reading] single_pass_max_characters`) stand at the end of the file. Nobody has measured the
  single call yet, neither its time nor its quality.
- The timeline in the dashboard's activity view shows every model call by role, with rejected answers hatched.
- To compare llama-server settings, let paperwatch run a day with each and compare `capacity`. Per-call numbers vary
  a lot with the paper, so judge by medians over many calls, not by a single paper.
