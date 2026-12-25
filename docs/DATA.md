# Data provenance and reuse

The [manifest](../sample_submissions/dataset_manifest.json) records hashes, passages, source links and expected behavior. The [source inventory](../scripts/sources.json) pins each upstream download. Twelve files come from public records. Three additional cases test specific behaviors.

| Files | Origin and preparation |
|---|---|
| `fomc-*.pdf` | Board of Governors, [2019 FOMC archive](https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm). The first four releases are included byte-for-byte. They share a statutory-mandate sentence and related policy language. Each pair is labeled institutional reuse. |
| `labor.pdf` and `labor.mp4` | [September 3 remarks](https://obamawhitehouse.archives.gov/the-press-office/2016/09/03/weekly-address-building-upon-legacy-labor-day) and [official video](https://obamawhitehouse.archives.gov/photos-and-video/video/2016/09/03/weekly-address-building-upon-legacy-labor-day). The text is a local PDF rendering. The video uses seconds 23.94–52.85 from the archive. |
| `middle.docx` and `middle.mp4` | [October 8 remarks](https://obamawhitehouse.archives.gov/the-press-office/2016/10/08/weekly-address-continuing-strengthen-middle-class) and [official video](https://obamawhitehouse.archives.gov/photos-and-video/video/2016/10/08/weekly-address-continuing-strengthen-middle-class). The video uses seconds 43.74–72.13. |
| `parks.docx` and `parks-brief.docx` | [August 20 National Park Service release](https://obamawhitehouse.archives.gov/the-press-office/2016/08/20/weekly-address-celebrating-100th-anniversary-national-park-service). The release's original summary and full remarks are separate Word documents. |
| `market.docx` | [April 16 competition policy release](https://obamawhitehouse.archives.gov/the-press-office/2016/04/16/weekly-address-ensuring-our-free-market-works-everyone). Independent control. |
| `cures.docx` | [December 3 Cures Act release](https://obamawhitehouse.archives.gov/the-press-office/2016/12/03/weekly-address-pass-21st-century-cures-act). Independent control. |
| `reference_data/` | Paragraphs 3–4 of the October 8 remarks, paragraphs 2–3 of the Labor Day remarks and the opening summary of the [December 24 holiday release](https://obamawhitehouse.archives.gov/the-press-office/2016/12/24/weekly-address-merry-christmas-president-and-first-lady). The holiday summary has no paired submission. |

`parks-copy.docx` is a byte copy of `parks-brief.docx`. `depot.docx` is the only LLM-generated submission, a fictional logistics memo by Codex. `empty.pdf` is a deliberate zero-byte upload. These three cases are excluded from the published-only run.

The [White House archive policy](https://obamawhitehouse.archives.gov/copyright/) describes government-produced material, and both original video pages designate the recordings public domain. FFmpeg cut and transcoded both videos to H.264 and AAC. Timestamps are relative to each clip. Text versions preserve the published paragraphs with whitespace normalized, administrative headings removed and a stray closing tag stripped. The press office originally published these pages as HTML.

## Independent news benchmark

The [Microsoft Research Paraphrase Corpus](https://www.microsoft.com/en-us/download/details.aspx?id=52398) consists of real news sentences with human labels. See Dolan and Brockett, [Automatically Constructing a Corpus of Sentential Paraphrases](https://www.microsoft.com/en-us/research/publication/automatically-constructing-a-corpus-of-sentential-paraphrases/), and Wang et al., [GLUE](https://openreview.net/forum?id=rJ4km2R5t7). The scripts use the [NYU ML GLUE mirror](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mrpc) at a fixed revision. The mirror points users to each dataset's original terms. Use this benchmark for research under the applicable terms. No MRPC sentences, parquet files or learned weights are distributed in the ZIP. Only aggregate measurements and sample row IDs are stored. Model pretraining exposure cannot be ruled out.

## Writing benchmark

[HAP-E](https://huggingface.co/datasets/browndw/human-ai-parallel-corpus) pairs the actual continuation of a published text with model continuations from the same prompt. Only the second human chunk is scored. The benchmark covers academic writing, blogs, fiction and news. It uses GPT-4o, Llama 3 8B Instruct and GPT-4o mini. [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) supplies human and ChatGPT answers to finance questions. We use the first answer on each side when both have at least 100 whitespace-delimited words.

[The benchmark script](../scripts/classifier.py) verifies upstream SHA-256 digests. Within each genre, it sorts source IDs by hash and assigns a different source to each pair. Five preliminary HAP-E records are reserved for development. The script also skips 480 HAP-E pairs and 200 HC3 pairs used in the pilot. GPT-4o mini appears only in the test portion of the final run. Each normalized text occurs only once across validation and main tests. The short-text check reuses a subset of test pairs. Published labels are accepted as supplied. The [classifier card](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1) gives no full training inventory, so previous exposure to these texts cannot be ruled out.

The [short-text study](../scripts/business.py) excludes those earlier source IDs. It samples HAP-E topics from the preceding human passage and HC3 topics from the question. No topic filters run in the detector. The pilot supplied 2,920 development pairs, followed by 640 different pairs. The final short-text check used another 240 pairs. Source order follows a stable hash. Excerpts are prefixes in the same length band and may end mid-sentence.

[The Yale AESLC collection](https://huggingface.co/datasets/Yale-LILY/aeslc) provides historical Enron email bodies as negative controls. Its original test split exposed a false alert. The revised rule uses separate training emails for calibration and the validation split for confirmation. Normalized duplicate emails are excluded across these splits. No email addresses, subjects or message bodies are exported.

Only aggregate measurements ship with the repository. The optional benchmark downloads its source files to `.sources/`. Follow the original dataset terms for use and redistribution.

## Reproduction

The sample files are ready to use. To rebuild, install `scripts/requirements-extra.txt` and run `python scripts/build_dataset.py`. The builder reuses the verified original PDFs because some official servers refuse automated requests. It downloads the archived pages and full videos unless supplied via `--cache PATH`. A changed source hash stops the rebuild. Container metadata can change, so rerun the pipeline and evaluation after rebuilding.
