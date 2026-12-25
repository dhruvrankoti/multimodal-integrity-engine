# Evaluation

The [assessment batch](sample_submissions/dataset_manifest.json) contains 12 public records, a byte-for-byte copy, one labeled LLM memo and an empty PDF. The engine scored 14 files and reported `empty_file` for the last one. An isolated second run rebuilt the index using only the 12 public records.

## Results

| Decision | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peer links, assessment | 11 | 1 | 79 | 0 | .917 | 1.000 | .957 |
| Peer links, public records only | 9 | 1 | 56 | 0 | .900 | 1.000 | .947 |
| References, assessment | 4 | 0 | 38 | 0 | 1.000 | 1.000 | 1.000 |
| References, public records only | 4 | 0 | 32 | 0 | 1.000 | 1.000 | 1.000 |
| Writing classifier, assessment | 0 | 0 | 10 | 1 | — | .000 | .000 |
| Original writing rule, HAP-E | 471 | 2 | 478 | 9 | .996 | .981 | .989 |
| Original writing rule, HC3 finance | 190 | 1 | 199 | 10 | .995 | .950 | .972 |
| Original rule, HAP-E 120-word excerpts | 115 | 1 | 119 | 5 | .991 | .958 | .975 |
| Current rule, fresh 60–99 words | 30 | 0 | 240 | 210 | 1.000 | .125 | .222 |
| Current rule, 100–199 words | 313 | 6 | 314 | 7 | .981 | .978 | .980 |
| MRPC, default retrieval | 952 | 309 | 269 | 195 | .755 | .830 | .791 |
| MRPC, predict every pair positive | 1147 | 578 | 0 | 0 | .665 | 1.000 | .799 |
| MRPC, separate logistic model | 1005 | 278 | 300 | 142 | .783 | .876 | .827 |

A peer decision is one unordered pair with a hit in either direction. Reference decisions pair each readable file with each of three archive texts. The engine never reads the manifest. The evaluator checks hashes, labels and expected failures after predicting the full batch. Six peer links are revisions of Federal Reserve statements. These labels measure source relationships, not misconduct. The sample informed development.

The independent [MRPC benchmark](docs/mrpc.json) measures paraphrase equivalence on 1,725 human-labeled news pairs. Positive labels account for 66.5%, so predicting every pair positive beats retrieval on F1. Default specificity was only 46.5%. The [optional model](docs/meaning.json) learned from 3,668 training pairs. Its F1 was .829 on 1,458 test pairs without sentences seen in training or validation. It classifies supplied pairs and does not affect the pipeline.

## Writing review

### Original rule

[HAP-E and HC3](docs/DATA.md) supply matched human and model-written texts. Generated text is the positive class. The classifier sees only text. It preserves case and scores balanced windows of up to 510 RoBERTa tokens. The score is 100 times the token-weighted mean of the model's positive-class outputs. It is uncalibrated. A score of 99 does **not** mean a 99% chance of model authorship.

The first trial incorrectly flagged 21 of 120 short human excerpts. We retired those pilot sources, then chose the lowest grid cutoff that kept observed human alerts at or below 2% in each validation genre and on 120-word prefixes. Validation used 240 pairs from four genres. The resulting **99.9** cutoff was fixed before evaluating fresh pairs. No fitting used the assessment files.

- **HAP-E** includes 480 new pairs, 160 each for GPT-4o, GPT-4o mini and Llama 3 8B Instruct. The old regularity heuristic detected 1 of 480 generated continuations. The new model detected 471 and falsely flagged two human continuations.
- **HC3 finance** includes 200 new pairs. On the 344 answers both systems scored, the old heuristic missed all 156 generated answers. The new model found 149. It also scored the 56 answers the old method skipped.
- **Short excerpts** reuse every fourth HAP-E test pair. Raising the cutoff from 99.5 to 99.9 reduced human false alerts from 13 to 1 on the same 120 excerpts, while generated-text misses rose from 4 to 5. On HC3, misses rose from 6 to 10 without reducing false alerts.

The [original benchmark results](docs/classifier.json) include abstentions, threshold sensitivity and results by genre and generator. A temporary Modal T4 ran this benchmark. Balanced public datasets cannot establish performance on student submissions or mixed authorship. The model provider does not list every training source.

### Why the memo was missed

All three paragraphs match the original Word text. All 133 words fit in one 145-token window. The positive label is correct. Direct RoBERTa inference scored **4.589**. Preserving line breaks gave 3.63–7.50 and dropping one sentence at a time gave 1.57–11.52. A separate ModernBERT check scored 1.72. This is a model error. Lowering the primary cutoff to catch it would also flag all ten historical controls. The memo is still a false negative and its report says *inconclusive*.

### Short business writing

[Benchmark results](docs/business.json) use a review alert as the positive decision. A missing alert on generated text counts as a miss, including one abstention in the 100–199 group. Keep the length groups separate. A positive score alone does not establish authorship.

| Length | Review rule on 0–100 scores |
|---|---|
| Under 60 words | Abstain |
| 60–99 | RoBERTa ≥ 99.99 and ModernBERT ≥ 98.523 |
| 100–199 | RoBERTa ≥ 99.9, or RoBERTa ≥ 99.8 and ModernBERT ≥ 97.378 |
| 200 or more | RoBERTa ≥ 99.9 |

Only the primary score goes in `ai_generated_probability`. A second pass runs only when it could change a decision. The JSON records the confirmation separately. No filenames, prompt terms or labels enter inference.

We selected the thresholds on 1,460 development pairs per band. For each primary cutoff we required the second model to exceed the highest eligible human score by 0.1 points, with a floor of 50.1. We maximized extra detections without extra human alerts. One of 433 historical emails then triggered the first short rule. We kept that split as a regression check and tightened only the 60–99 rule. The new primary cutoff leaves a gap of 0.01 to 100, one tenth of the standard gap. Of 3,389 separate training emails, those reaching the pilot primary cutoff of 99.95 set a maximum verifier score of 98.423. We added 0.1 to that maximum.

- **60–99 words.** The previous engine abstained on all of them. On untouched pairs the revised rule detected 19/120 business and 11/120 general continuations. No alerts on 240 paired human texts or 411 additional emails. It also cleared the original false alert. On the earlier 320 generated excerpts, detections fell from 198 with the rejected rule to 38 with the shipped rule.
- **100–199 words.** On 320 new pairs detections rose from 310 to 313. All three gains came from finance. The six human alerts remained, including one among 60 business passages. All 60 generated business passages already triggered the original rule.
- **Complete finance answers.** On Windows CPU, 60–99 word detections rose from 0 to 8 of 52. At 100–199 words they rose from 211 to 213 of 225. Neither policy flagged any of the 450 human answers.

The paired tests ran on a temporary T4. Business topics came from prompts, and finance answers came from HC3. These are proxies for student writing. The datasets cannot guarantee zero additional false alerts in new domains. The modest gain on longer submissions and low short-text recall are reasons to check drafts manually.

## Checks and failures

- [Labor Day](reports/labor.mp4.md) matched PDF page 1 at 16.13 seconds. [The second clip](reports/middle.mp4.md) matched Word paragraph 3 at 4.80 seconds. Differences from the published scripts were 4 edits in 73 words and 2 in 65. Both clips feature the same speaker.
- The [parks summary](reports/parks-brief.docx.md) matched its copy at 100% coverage. One passage matched the full speech at .830 cosine with .315 word-set Jaccard. The two independent controls had zero overlap.
- Two unrelated speeches ended with “Have a great weekend.” That exact phrase caused the false peer link. Requiring more matched words would also hide short quotations.
- The classifier missed [the generated logistics memo](reports/depot.docx.md), scoring it 4.589. All ten eligible historical controls were below the cutoff. Speech, the empty PDF and a duplicated control were excluded. The score never changes the overlap risk tier.
- Tests verified that five documents sharing a 150-word passage received no credit for it. A muted MP4 and an empty PDF produced warnings while a valid file in the same batch still scored.

## Threshold and runtime

The .75 cutoff had the best balanced accuracy on the 408-pair MRPC validation grid. At .65, .75 and .85, validation recall fell from .946 to .867 to .667. [Sample false links](docs/metrics.json) fell from five to one to one. Exact matching runs at every cutoff.

FAISS Flat checks every vector, trading quadratic batch work for exact search. The [Windows CPU run](reports/batch_summary.json) took 40.43 seconds across recorded stages, excluding setup. A [Modal CPU check](docs/modal.json) at the pilot cutoff reproduced the Windows scores, matrix and MRPC counts. Transcript boundaries differed by up to 40 ms.

## Reproduce

After [setup](README.md), run these commands from the root. The last four download public benchmark data. The writing benchmark defaults to CPU and can take a while.

```bash
python -m pip install -r scripts/requirements-extra.txt
python -m pytest -q
python -m scripts.evaluate
python -m scripts.benchmark
python -m scripts.meaning
python -m scripts.classifier
python -m scripts.business
```

With an authenticated Modal CLI, `modal run modal_job.py` sends the bundled samples, references and selected code to a temporary CPU worker. It may consume credits. Run `python -m scripts.compare_modal` locally to compare results.
