# Active recipient selection for email outreach

A sender can contact only part of a campaign's audience. **Whom should they
contact first, and how should the next batch change as responses arrive?**
This repository simulates that decision on historical email campaigns. The
goal is to reach as many eventual openers as possible in the first *K* sends.

[Research](#research-question) · [Model](#how-the-model-works) · [Repository map](#repository-map) · [Setup](#setup-and-data) · [Experiments](#run-experiments) · [Results](#read-the-results)

## Research question

[Žid, Alves and Kordík, *Active Recommendation for Email Outreach Dynamics* (CIKM 2025)](literature/sae-mab-ts.pdf)
treat each recipient as an arm in a multi-armed bandit. A shallow autoencoder
(SAE) learns which recipients tend to open the same campaigns. For a new
campaign, the policy uses early opens to update other recipients' scores and
selects batches with Thompson sampling. It needs no message text or recipient
attributes.

[Our draft, *Leveraging implicit negative feedback for active recipient selection in email outreach*](paper/main.tex),
asks how much the sender can learn from **unanswered sends**. Imagine two
campaigns with the same openers so far. In one, a group that usually responds
together has already received the message and nobody in it has opened. In the
other, the sender has yet to contact that group. An opens-only policy sees the
same evidence in both cases.

We study two changes to the reference policy. First, a second SAE learns from
sent messages with no recorded open. Second, the score separates the chance
of obtaining an open from the value of learning from it before the deadline.
The [experimental design](paper/sections/experiments.tex) compares these
changes together and separately. **The manuscript is a draft.** The
[results section](paper/sections/results.tex) lists planned analyses and the
quantitative conclusions are pending.

## How the model works

### Learn from earlier campaigns

The training matrices have one row per campaign and one column per recipient.
Given sends `S` and opens `X`, the full model trains one SAE on `X` and another
on `S − X`. Each network learns to reconstruct a complete campaign from a
partially masked row. Both remain fixed during a new campaign.

| Recipient state at a decision | Positive input | Negative input |
| --- | ---: | ---: |
| Yet to be contacted | 0 | 0 |
| Contacted, no open observed yet | 0 | 1 |
| Open observed | 1 | 0 |

For example, someone contacted at hour zero who opens at hour three contributes
to the negative input at hour two and the positive input at hour four. A send
alone gives no guarantee that the recipient saw the message.

### Choose the next batch

At each decision the full model uses three signals.

| Signal | Meaning | Implementation |
| --- | --- | --- |
| φ | Recent engagement, measured by recency-weighted opens divided by recency-weighted sends | `phi_score` |
| *f* | Evidence about this campaign, combining the positive SAE logit with the sign-reversed negative logit | `non_naive_f` |
| *p* | How strongly an isolated open differentiates other recipients, measured by four times the variance of their predicted scores | `p_score` |

The [proposed policy](paper/sections/model.tex) multiplies opening propensity
by the value of an open.

```text
propensity  π = α φ + (1 − α) f
value       u = (1 − β) + β p
arm score   s = π u
```

Before the first observed open, α is one and history determines propensity.
As more opens arrive, α decreases and campaign evidence gains weight. Meanwhile
β falls linearly to zero at the deadline, when there are no later decisions
left to inform.

The policy draws from `Beta(Gs, G(1−s))` for each candidate and contacts those
with the largest draws. Each recipient can be selected once. The last draw
orders the remaining audience. The score controls sampling and has no guarantee
of probability calibration.

### Compare variants

The [tracked search templates](src/email_outreach/notes/configs) determine
which policy runs. All three use the CLI model name `contextual_bandit`.

| Template | Campaign evidence | Historical rate and influence | Selection score |
| --- | --- | --- | --- |
| `full_model` | Joint opens and outstanding sends | Recent rate, variance | Factored, adaptive α and decaying β |
| `feedback_only` | Joint opens and outstanding sends | Uniform rate, mean | Original additive score |
| `scoring_only` | Average of single-opener predictions | Recent rate, variance | Factored, adaptive α and decaying β |

The [reference implementation described in the draft](paper/sections/background.tex)
combines single-opener averaging with the original additive score. There is no
separate tracked baseline grid. To measure just the negative channel's effect,
keep joint positive inference and set `negative_feedback_ratio` to zero.
Switching to `scoring_only` also changes how the model processes opens.

## Repository map

```text
paper/
├── main.tex, references.bib      Manuscript entry point and bibliography
├── sections/                     Motivation, baseline, model, protocol and results
├── figures/fig_pipeline.tex      Model diagram (mock/ holds layout examples)
└── tables/search.tex             Full-model hyperparameter search space
literature/sae-mab-ts.pdf         Reference paper describing SAE–TS and XCampaign
pyproject.toml                    Package dependencies and CLI entry points
requirements.txt                  Pinned environment, including notebook dependencies
Makefile                          Installation, formatting and static checks
run_experiments.sh                Search and test one or more prepared versions
src/email_outreach/
├── utils/                        Package paths, Parquet loading and random seeds
├── sae_based_mab/
│   ├── dataset.py                AutoencoderDataset, splits, channel inputs and delays
│   ├── sae.py                    ShallowAutoencoder training and inference
│   ├── sae_based_mab.py          ContextualBanditWithAutoencoder.fit and .predict
│   ├── coef_scheduler.py         Schedules for α and β
│   ├── template_weight.py        Uniform and exponential campaign weights
│   ├── config.py                 Model settings and ContextualBanditMetrics records
│   ├── metrics.py                Recall-AUC, recall and precision by budget
│   └── abstract_mab.py           AbstractContextualModel.grid_search and .test
├── experiment_utils/
│   ├── run_grid_search.py        grid-search entry point
│   ├── test_any_model.py         test-any-model entry point
│   ├── experiment_constants.py    Search and test output paths
│   └── metric_loader.py          Load saved predictions from experiment folders
├── notes/
│   ├── configs/                  Tracked JSON search templates
│   ├── experiment_summary.py     Tables and plots for the summary notebook
│   └── dep/                      Older exploratory notebooks
├── interpretability/             Analysis of history, influence and factored scores
├── additional_data/              Exploratory projections and ranking analyses
├── data/subsets/                 Local sender files (ignored)
└── experiments/                  Local searches and test_set/ outputs (ignored)
tests/                            Local unittest suite when present
```

## Setup and data

Use Python 3.12+ from the repository root. An editable install keeps data and
outputs under `src/email_outreach/`. The package resolves these paths relative
to its installed source directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
grid-search --help
test-any-model --help
```

The dataset is excluded from Git. The reference paper points to the
[authors' XCampaign repository](https://github.com/zidcenek/Active-Learning-for-Email-Interaction-Dynamics).
For sender 1, place the input at
`src/email_outreach/data/subsets/sender_mails_1.parquet`. Each row represents
a sent message. Other senders use `sender_mails_<sender_id>.parquet`.

| Column | Expected meaning |
| --- | --- |
| `mailshot_id` | Campaign identifier. Sorting it must give chronological order. |
| `user_id` | Recipient identifier shared across campaigns |
| `opened` | Binary eventual outcome, recorded even if the open was late |
| `time_to_open` | Duration readable by `pandas.to_timedelta`, such as `00:45:00`. Leave missing for non-opens. |

The paper uses one sender with about 14.9 million sends across 160 campaigns.
The loader removes campaigns with fewer than 100 records and keeps the first
record for each campaign–recipient pair. Of the 159 remaining campaigns, the
first 144 form the initial training history, the next five support model
selection and the last ten are held out for testing.

At each fit, the model keeps recipients with at least one previous open.
For each replay, eligible recipients are those in that history who actually
received the campaign. The simulation preserves their recorded outcomes, so
it cannot estimate how changing the send time would change someone's decision
to open.

## Run experiments

### 1. Prepare a version

Choose a template and a fresh run name. The CLI reads its working copy from
`experiments/` and rewrites that copy with the effective settings. Reusing a
version can overwrite outputs or mix old and new repetitions.

```bash
pkg=src/email_outreach
variant=full_model
version=full_model_v1
run="$pkg/experiments/1/contextual_bandit/$version"
test_run="$pkg/experiments/test_set/1/contextual_bandit/$version"
mkdir -p "$run"
cp "$pkg/notes/configs/$variant/grid_search_config.json" "$run/"
```

### 2. Select hyperparameters with grid-search

```bash
grid-search --sender_id 1 --model contextual_bandit --version "$version" \
  --split_sizes 5 10 --n_jobs 3 --n_samples 128
```

The two split sizes reserve **five validation campaigns and ten test campaigns**.
Each candidate trains once and replays the same five validation campaigns
with shared simulated delays. The highest audience-weighted mean Recall-AUC
wins. The search writes the selected hyperparameters to `$test_run/config.json`.

**Set `--n_samples` explicitly.** The CLI reads `param_grid` and `random_state`
from JSON. Run settings such as sample count, split sizes and parallel jobs
come from CLI arguments or their defaults. Omitting `--n_samples` materializes
all 8,398,080 full-model combinations, even with 128 in the template.

### 3. Evaluate the selected configuration with test-any-model

```bash
test-any-model --sender_id 1 --model contextual_bandit --experiment_version "$version" \
  --split_sizes 10 --n_jobs 2 --repetitions 10
```

Testing takes **one split size**. Keep it equal to the test count reserved
during search. The first test fit uses all 149 earlier campaigns, including
validation. Each subsequent fit adds the preceding campaign to the history.
The chosen hyperparameters and epoch count stay fixed. Ten repetitions over
ten campaigns produce 100 fits with separate output folders.

To evaluate an existing configuration without another search, place a
single model parameter dictionary in the new test version's `config.json`.
For example, the following replays the first candidate from the search above.
Use validation scores for model selection and reserve the test set for the
comparisons you plan to report.

```bash
candidate_version=full_model_candidate_0
candidate_dir="$pkg/experiments/test_set/1/contextual_bandit/$candidate_version"
mkdir -p "$candidate_dir"
cp "$run/exp_0/config.json" "$candidate_dir/"
test-any-model --sender_id 1 --model contextual_bandit --experiment_version "$candidate_version" \
  --split_sizes 10 --n_jobs 1 --repetitions 1
```

**Shorter runs.** For a workflow check, use `--n_samples 1` during search,
`--repetitions 1` during testing and `--n_jobs 1` for both. This still refits
on all ten test campaigns. Reduce worker counts if memory is tight.

**Batch runs.** After step 1, `./run_experiments.sh "$version"` runs steps 2
and 3 with the settings shown above. It accepts multiple prepared version
names and processes them sequentially for sender 1.

## Read the results

| Location | Contents |
| --- | --- |
| `$run/grid_search_metadata.json` | Split sizes, seed, grid and run settings |
| `$run/exp_<i>/` | Candidate `config.json` and validation `results_summary.json`, starting at 0 |
| `$run/all_results.csv` | One row per candidate, including score, recall and precision |
| `$run/grid_search_summary.json` | Best configuration, score and top candidates |
| `$test_run/exp_<campaign>_<repetition>/` | Effective `config.json` and per-recipient `results.csv.gz`. Campaigns start at 1 and repetitions at 0. |

### What the metrics measure

The simulator schedules 24 batches two hours apart. Each contains
`floor(0.15 × m / 24)` recipients, where *m* is the training population.
It samples an exponential delay with mean equal to the absolute recorded
delay for each available duration. Missing durations never reveal an open
during replay. Each update checks every previous batch.

Recall at budget *τ* measures the share of **eventual openers** in the first
`ceil(τ × N)` positions, where *N* is the current eligible audience. Opens
after the 48-hour deadline still count. Because *m* and *N* differ, the
adaptive phase can cover more than 15% of the audience. In the draft's
first test campaign, 24 batches of 817 cover 19,608 of 100,340 recipients
(19.54%).

Recall-AUC integrates recall over the fraction contacted. A larger area
means openers tend to appear earlier. In `all_results.csv`, the default
`recall_0` through `recall_6` correspond to **85%, 75%, 50%, 35%, 25%, 15%
and 5%** sent, in that order. Precision uses the same column order.

### Inspect a test version

Run this from the repository root after testing. It computes the two early
budgets highlighted in the draft and averages repetitions within each campaign.

```python
import pandas as pd

from email_outreach.experiment_utils.experiment_constants import get_test_folder_path
from email_outreach.sae_based_mab.config import ContextualBanditMetrics
from email_outreach.sae_based_mab.metrics import (
    calculate_auc,
    calculate_recall_precision_at_quantiles,
)

root = get_test_folder_path(1, "contextual_bandit", "full_model_v1")
rows = []
for path in root.glob("exp_*_*/results.csv.gz"):
    _, campaign, repetition = path.parent.name.split("_")
    metrics = ContextualBanditMetrics.from_csv_gz(path.parent)
    _, recall, _ = calculate_recall_precision_at_quantiles(metrics, quantiles=[0.95, 0.85])
    rows.append((int(campaign), calculate_auc(metrics), *recall))

scores = pd.DataFrame(rows, columns=["campaign", "Recall-AUC", "R@5%", "R@15%"])
print(scores.groupby("campaign").mean())
```

The metric helpers keep eligible rows and sort by descending `prediction - stage`,
so earlier batches come first. Use the campaign index in the folder name to
pair versions. Each test file contains a single campaign indexed locally as
`mailshot_id=0`.

For curves and comparison tables, set `EXPERIMENTS` and `REFERENCE` in the
[summary notebook](src/email_outreach/notes/experiment_summary_template.ipynb).
Map each display name to its test version directory and choose one display
name as the reference. Its summaries pool runs. For paired comparisons, compare the
campaign means above across versions and report variation across campaigns.

## Development

`make check` checks formatting, lint and types. Run the local unit tests
separately with `python -m unittest discover -s tests` when available.
[AGENTS.md](AGENTS.md) maps the equations to implementation details, lists
regression checks and gives the manuscript build commands.
