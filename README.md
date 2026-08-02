# PR Model Inversion: LFM2.5-350M + Unsloth

This project contains a Google Colab fine-tuning notebook for a narrow
pull-request origin classifier. It follows the Model Inversion idea:

1. Detect whether a PR most likely came from the OpenAI/Codex family, the
   Anthropic/Claude family, or neither.
2. Route Codex-authored PRs to a Claude reviewer.
3. Route Claude-authored PRs to a GPT reviewer.
4. Abstain to a default or human reviewer when evidence is weak or conflicting.

The notebook is:

    notebooks/model_inversion_lfm25_350m_unsloth.ipynb

The paired percent-format source is:

    notebooks/model_inversion_lfm25_350m_unsloth.py

## Why this model

LiquidAI/LFM2.5-350M was released on March 31, 2026. It is the current Liquid
AI model at the requested 350M size, with a 32K context window and official
Unsloth SFT/LoRA support.

Liquid explicitly says the model is not intended for general programming. This
project uses it only for a narrow structured classification task and includes:

- a character n-gram logistic-regression baseline;
- repository-disjoint train, validation, and test splits;
- an explicit unknown class;
- calibrated confidence and abstention;
- deterministic routing outside the model;
- a warning that authorship attribution is probabilistic, not proof.

## Run in Google Colab

1. Open https://colab.research.google.com/.
2. Choose File > Upload notebook.
3. Upload notebooks/model_inversion_lfm25_350m_unsloth.ipynb.
4. Choose Runtime > Change runtime type > GPU.
5. Run the cells in order.
6. Leave DATA_MODE as huggingface to build a balanced OSAPRD pilot.
7. Use demo only for a synthetic smoke test, or upload/drive for custom JSONL.

The default uses 16-bit LoRA. A 350M checkpoint is small enough for this to be
more reliable than 4-bit QLoRA on a typical Colab GPU. The notebook prints the
actual GPU and VRAM because Colab does not guarantee a particular accelerator.

## Verified Colab run

The OSAPRD path was run end to end on a Colab Tesla T4 on August 2, 2026:

- 1,500 records loaded: 500 Claude, 500 Codex, and 500 unknown;
- 1,483 remained after exact deduplication;
- repository-disjoint splits: 890 train, 316 validation, 277 test;
- 3 epochs, 336 optimizer steps, 5,013,504 trainable LoRA parameters;
- raw test macro-F1: 0.9376;
- selective macro-F1: 0.9513 at 0.9206 coverage;
- 10-bin ECE: 0.0205 and multiclass Brier score: 0.0827;
- character n-gram baseline macro-F1: 0.8282.

The saved Colab notebook is:

    https://colab.research.google.com/drive/12-MitHFIr_Lwv0UlImfG9kmQ315USH_w

Artifacts were copied to `MyDrive/model-inversion-lfm25-350m`. These are pilot
results on heuristic cohort labels, not proof of authorship or production
readiness.

The adapter is also published publicly at:

    https://huggingface.co/Codingstark/LFM2.5-350M-PR-Origin

GitHub contains the reproducible notebook, schema, inference code, model card,
metrics, and manifests. Model binaries and generated ZIP archives are excluded
from GitHub because the canonical release is hosted on Hugging Face.

Local downloads are under `model-release/`:

- `Codingstark-LFM2.5-350M-PR-Origin/`: clean Hugging Face repository files;
- `Codingstark-LFM2.5-350M-PR-Origin-hf.zip`: upload-ready adapter package;
- `model-inversion-lfm25-350m.zip`: complete Colab output including resumable
  checkpoints.

## Hugging Face dataset selection

The default source is OSAPRD/OSAPRD, pinned to repository revision:

    1c8ed7b6963ae31e4b601fdbfdbe83b8e8817c82

OSAPRD is the best match found for this task. Its published card reports:

- 4,910,698 pull requests in total;
- 693,698 Claude pull requests;
- 2,509,669 Codex pull requests;
- 517,880 human pull requests;
- patch-level FileChangeRecords linked to PR-level PullRequestRecords.

The complete dataset is 44.2 GB. The notebook does not download it all. It
lists the revision-pinned repository files, deterministically selects paired PR
and file-change Parquet shards, and downloads only enough shards to collect 500
Claude, 500 Codex, and 500 unknown records. Unknown is balanced across human,
Copilot, Cursor, and Devin cohorts.

OSAPRD attribution is heuristic. The loader records
osaprd_cohort_heuristic with confidence 0.8 rather than presenting the cohort
as verified authorship. For a production detector, manually audit a sample and
replace or supplement labels with controlled generation logs.

## Real dataset format

Each JSONL row must validate against pr_origin.schema.json. Minimal example:

    {
      "id": "owner-repo-123-codex",
      "repo": "owner/repo",
      "task_id": "issue-123",
      "title": "Handle failed cache writes",
      "body": "Preserve the original cause.",
      "branch": "feature/cache-errors",
      "commit_messages": ["Handle cache write failures"],
      "diff": "diff --git a/cache.ts b/cache.ts\n...",
      "author_family": "codex",
      "provenance": {
        "source": "controlled_generation_log",
        "confidence": 1.0,
        "provider": "openai",
        "model": "record the exact model",
        "version": "record the exact version"
      }
    }

For a defensible experiment:

- use controlled generation logs or explicit, auditable provenance;
- include Codex, Claude, human, mixed, and other-model examples;
- group all variants of one task and repository in a single split;
- keep a later-time and unseen-repository test set;
- remove exact and near duplicates before splitting;
- scan diffs for secrets and personal information;
- retain repository license and source metadata;
- do not interpret demo-data metrics.

Greptile reported 500 Claude PRs and 500 Codex PRs in its experiment. Treat
about 1,000 balanced, provenance-verified examples as a sensible pilot target,
not a guarantee of accuracy.

## Routing logic

The notebook first checks strong explicit signals:

- a title prefix such as [codex] or [claude];
- a branch prefix such as codex/ or claude/;
- a Co-authored-by trailer naming Codex or Claude.

Conflicting explicit signals cause an immediate abstention. If no explicit
signal exists, the fine-tuned SLM scores all three canonical labels. It routes
only when both the calibrated probability and top-two margin clear their
thresholds.

The model input excludes branch and commit metadata and masks model-family
names in the PR content. This prevents the fallback model from merely learning
the same explicit strings used by the deterministic first stage.

## Outputs

The primary artifact is an adapter under:

    /content/model-inversion-lfm25-350m/adapter

The notebook also writes:

- run_manifest.json with versions, revision, seed, and LoRA settings;
- metrics.json with baseline, macro-F1, calibration, and coverage;
- resumable checkpoints;
- optional merged 16-bit and GGUF Q4_K_M exports;
- optional Google Drive and Hugging Face Hub copies.

Google Drive persistence is enabled by default, so a completed Colab run copies
the adapter, manifest, and metrics to `MyDrive/model-inversion-lfm25-350m`.

## Sources

- Liquid AI model documentation:
  https://docs.liquid.ai/lfm/models/lfm25-350m
- Liquid AI model card:
  https://huggingface.co/LiquidAI/LFM2.5-350M
- Liquid AI Unsloth guide:
  https://docs.liquid.ai/lfm/fine-tuning/unsloth
- Unsloth LFM2.5 guide:
  https://unsloth.ai/docs/models/tutorials/lfm2.5
- Unsloth fine-tuning guide:
  https://unsloth.ai/docs/get-started/fine-tuning-llms-guide
- Greptile Model Inversion methodology:
  https://www.greptile.com/blog/model-inversion
- OSAPRD agentic PR dataset:
  https://huggingface.co/datasets/OSAPRD/OSAPRD
- Google Colab resource limits:
  https://research.google.com/colaboratory/faq.html
- LFM Open License:
  https://www.liquid.ai/lfm-license

## License note

LFM2.5 and derivatives are governed by the LFM Open License v1.0, including
commercial-use conditions. Check the current license before distributing a
merged model or adapter, and preserve required license and attribution notices.
