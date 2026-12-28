# Working on active recipient selection

## Research context

This repository evaluates **which recipients to contact next** in a new email
campaign. Each recipient is an arm that can be selected once. A policy orders
the audience in batches, learning from responses as they arrive. The objective
is to reach as many eventual openers as possible within a sending budget.
All evaluation is offline.

[Žid, Alves and Kordík (CIKM 2025)](literature/sae-mab-ts.pdf) introduced the
XCampaign dataset and a policy combining a shallow autoencoder (SAE) with
Thompson sampling. The reference policy transfers evidence from observed
openers to the rest of the audience using one fixed network.

[Our draft](paper/main.tex) asks whether **sent but still unopened** messages
improve recall at small budgets. It adds a second SAE for provisional negative
feedback and separates the propensity to open from the value of an open for
later decisions. These are separate experimental factors. The draft's main
comparison, ablations and interpretation of ranking changes are still pending.

## Repository map

```text
paper/
├── main.tex, references.bib      Manuscript entry point and citations
├── sections/                     background.tex, model.tex, experiments.tex, results.tex
├── figures/fig_pipeline.tex      TikZ model diagram
└── tables/performance.tex        Test performance by policy and budget
literature/sae-mab-ts.pdf         Original paper
pyproject.toml, requirements.txt  Package metadata, scripts and environment pins
Makefile, run_experiments.sh      Development tools and experiment wrapper
src/email_outreach/
├── utils/                        constants.py, data_loader_utils.py, common_utils.py
├── sae_based_mab/
│   ├── dataset.py                Cleaning, splits, user mapping, delays, channel datasets
│   ├── sae.py                    ShallowAutoencoder and weighted reconstruction loss
│   ├── sae_based_mab.py          ContextualBanditWithAutoencoder and campaign replay
│   ├── template_weight.py        Historical campaign weights
│   ├── coef_scheduler.py         α and β scheduler factories
│   ├── config.py                 Model dataclass and metric serialization
│   ├── metrics.py                Audience filtering, ordering, recall, precision and AUC
│   └── abstract_mab.py           AbstractContextualModel.grid_search and .test
├── experiment_utils/             run_grid_search.py, test_any_model.py, paths and loaders
├── notes/                        experiment_summary.py, template notebook and older notebooks in dep/
│   └── configs/                  full_model, feedback_only and scoring_only grids
├── interpretability/             Analysis of φ, p and factored scores
├── additional_data/              Exploratory notebooks and projections
├── data/subsets/                 Ignored sender Parquet files
└── experiments/                  Ignored working configs, searches and test_set/ results
tests/                            Local unittest files when present
```

## Follow one campaign through the code

### 1. Construct the training history

`AutoencoderDataset.from_disk_data_split` calls `load_data_for_sender` and
`_clean_mails`. Campaigns with fewer than 100 records are removed before
deduplicating `(mailshot_id, user_id)` pairs. Sorted campaign IDs determine
chronology and are remapped to dense indices.

Both experiment runners require at least one recorded open in the training
history. Build the user mapping on that history alone. Held-out datasets
reuse it so every column still refers to the same recipient. The eligible
audience is the intersection of mapped users and actual campaign recipients.

The matrices have shape `(campaigns, training users)`. If `S` is sends and
`X` is opens, the positive channel is `X` and the negative channel is `S − X`.
An unsent pair is zero in both. Taking `1 − X` would incorrectly treat every
unsent message as negative feedback.

### 2. Fit the networks

`ContextualBanditWithAutoencoder.fit` builds the historical weighting function,
creates the positive SAE and optionally trains a separate negative SAE.
`PositiveAutoencoderDataset` and `NegativeAutoencoderDataset` provide input
and target pairs. All three tracked grids use `legacy_sae=false`. When noise
is enabled this redraws the mask on each presentation and reconstructs the
complete row. Legacy mode reuses a fixed mask and trains on the masked target.

`ShallowAutoencoder.logit` encodes the row, applies LayerNorm and dropout,
decodes it and subtracts the direct diagonal contribution. `forward` applies
the sigmoid. Training uses weighted binary cross-entropy, AdamW and a 0.97
learning-rate multiplier per epoch. Validation loss is diagnostic. Both
networks run for the configured epochs and stay fixed throughout replay.

### 3. Replay sends and delayed opens

`predict` starts each campaign with empty send and open state. At each stage,
`predict_batch` selects the largest sampled scores among remaining candidates.
`update_opens` revisits **all** earlier batches using elapsed time since each
send. An unanswered send enters the negative state. A later open removes it
from that state and adds it to the positive state.

`_simulate_time_to_open` samples an exponential wait with the absolute recorded
duration as its mean in minutes. Zero is immediate and missing means infinity.
`select_opened_indices` checks the delay itself, so synthetic non-openers need
missing delays. The policy can see only responses revealed by that stage.
`predict_final_send` uses the last update to rank the remaining audience.

### 4. Map the paper to the score

Use [background.tex](paper/sections/background.tex) for the implemented
baseline and [model.tex](paper/sections/model.tex) for the extension.
`ContextualBanditWithAutoencoderConfig` defaults to the older policy. The
[full-model template](src/email_outreach/notes/configs/full_model/grid_search_config.json)
selects the proposed computation.

| Quantity | Code and invariant |
| --- | --- |
| Historical rate φ | `phi_score` calls `popularity_tensor`. Apply identical weights to opens and sends. Exponential `half_life` is a fraction of the campaign-index span. |
| Influence p | `p_score` feeds one-hot opens to the positive SAE in blocks. Exclude the opening recipient. `p_type="var"` uses four times the population variance (`correction=0`). |
| Campaign score f | `get_f` dispatches to `calculate_f` for the mean of isolated predictions or `non_naive_f` for joint inputs. The latter uses `σ(γ((1−ρ)z⁺ − ρz⁻))` with both channels. |
| History weight α | `AdaptiveCoefScheduler` returns `κ / (κ + observed_opens / m)`. The JSON key for κ is `alpha_params.dumping`. Before any observed open, α is one. |
| Information weight β | `LinearBetaScheduler` returns `β₀(1 − stage / num_splits)`. Use `linear_decay` for this schedule. The older `linear` option interpolates by batch size. |
| Arm score s | `get_s` selects `calculate_s` for `αφp + (1−α)f` or `calculate_s_revised` for `(αφ + (1−α)f)(1−β + βp)`. |
| Sampling | `calculate_samples` draws `Beta(Gs, G(1−s))` with shapes clamped below at `1e-12`. At the deadline β is zero, but the ranking remains stochastic. |

`phi_score` and `p_score` are cached on each model instance. Create a fresh
model for each new training history, as the runners do. Keep influence
calculations batched to avoid storing a full recipient-by-recipient matrix.

## Configure an experiment

| Template | `double_sae` | `naive_f` | `revised_s` | Rate and influence |
| --- | --- | --- | --- | --- |
| `full_model` | true | false | true | Exponential, variance |
| `feedback_only` | true | false | false | Uniform, mean |
| `scoring_only` | false | true | true | Exponential, variance |

- `negative_feedback_params.negative_weight` weights ones in the negative
  training target. `negative_feedback_ratio` in the same dictionary sets ρ
  at inference. `f_params.f_confidence` scales the combined logit by γ.
- To isolate the negative channel, set ρ to zero while keeping `naive_f=false`.
  Switching to `scoring_only` also changes positive inference. For matched-state
  analysis, hold openers, decision time and eligible candidates fixed.
- For a new hyperparameter, check the config dataclass, its explicit `to_dict`,
  the consuming factory or model method and the relevant JSON grids. Each
  `param_grid` value is a list. A nested dictionary is one complete choice.
  The search templates record the candidate values.

## Run search and test from the repository root

Use Python 3.12+. Activate the existing virtual environment or create one
with `python3.12 -m venv .venv`. The editable install anchors paths under
`src/email_outreach/`. Sender 1 requires `data/subsets/sender_mails_1.parquet`
there, with `mailshot_id`, `user_id`, binary `opened` and a pandas-readable
`time_to_open` duration.

```bash
source .venv/bin/activate
python -m pip install -e '.[dev]'

pkg=src/email_outreach
variant=full_model
version=full_model_v1
run="$pkg/experiments/1/contextual_bandit/$version"
test_run="$pkg/experiments/test_set/1/contextual_bandit/$version"
mkdir -p "$run"
cp "$pkg/notes/configs/$variant/grid_search_config.json" "$run/"

grid-search --sender_id 1 --model contextual_bandit --version "$version" \
  --split_sizes 5 10 --n_jobs 3 --n_samples 128

test-any-model --sender_id 1 --model contextual_bandit --experiment_version "$version" \
  --split_sizes 10 --n_jobs 2 --repetitions 10
```

- Choose a fresh version. The search rewrites the working JSON and existing
  result folders can retain files from earlier runs. Both CLIs instantiate
  `ContextualBanditWithAutoencoder`. The version selects the directory.
- **Always specify the sample count for a sampled search.** The CLI takes
  `param_grid` and `random_state` from JSON. Omitting `--n_samples` materializes
  all 8,398,080 full-model combinations. The default search seed is 42.
- For a smaller check, use `--n_samples 1` for search, `--repetitions 1` for
  testing and `--n_jobs 1` for both. The same split still runs ten test fits.
  For the paper settings, `./run_experiments.sh "$version"` runs both commands
  after the working config has been prepared.

## Verify the evaluation

The [protocol](paper/sections/experiments.tex) uses 159 cleaned campaigns.
Preserve the following distinctions when changing the experiment code.

1. **Selection.** Fit each candidate once on 144 campaigns. Share simulated
   validation delays across candidates and reset state between the next five
   campaigns. Rank by audience-weighted validation Recall-AUC. Inspect
   `$run/all_results.csv` and `$run/grid_search_summary.json`. The winning
   parameter dictionary goes to `$test_run/config.json`.
2. **Testing.** The single test split size matches the count reserved during
   search. Refit on 149 through 158 earlier campaigns, with fixed settings.
   Never use the target campaign for fitting or early stopping. The test
   runner derives per-fit seeds from a generator seeded with 43.
3. **Budgets.** Use 24 batches over 2,880 minutes. Each batch contains
   `floor(0.15m/24)` users, where *m* is the training population. Recall uses
   `ceil(τN)` positions for eligible audience *N*. Count eventual opens even
   if they arrive after the deadline.
4. **Metrics.** `calculate_auc` integrates the linearly interpolated recall
   curve over the fraction contacted using the trapezoidal rule.
   It and `calculate_recall_precision_at_quantiles` filter on
   `present_in_prediction`, rank by descending `prediction - stage` and skip
   campaigns with zero openers. A sent fraction τ corresponds to quantile
   `1 − τ`. The stored prediction is a sampled value.
5. **Comparisons.** Read `$test_run/exp_<campaign>_<rep>/results.csv.gz` via
   `ContextualBanditMetrics.from_csv_gz(folder)`. The folder indices start at
   campaign 1 and repetition 0. Each single-campaign file uses local
   `mailshot_id=0`. Preserve the folder index when pairing versions and
   average repetitions within each campaign first. The summary notebook pools
   runs. See the [campaign-level example](README.md#inspect-a-test-version).

## Check changes and build the paper

- `make check` runs isort, Black, pylint and mypy on `src/`. `make format`
  rewrites imports and formatting across that tree.
- Run `python -m unittest discover -s tests -v` when the local suite is present.
  `test_campaign_evaluation.py` checks resets, epoch counts and held-out data.
  `test_influence.py` covers diagonal exclusion and partial blocks.
  `test_linear_beta.py` checks the schedule and final score.
- For synthetic CLI fixtures, include at least 100 records per campaign and
  enough training openers for a nonempty batch (160 with the default schedule).
  Include delayed opens spanning several batches and users outside the audience.

The manuscript uses the bundled CAS class, pdfLaTeX and BibTeX. From the
repository root, build `paper/build/main.pdf` with these commands.

```bash
cd paper
mkdir -p build
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build main.tex
bibtex build/main
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build main.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build main.tex
```

Check `build/main.log` for unresolved citations or references. The draft marks
unfinished analyses with `\pending`. Files in `figures/mock/` are layout
examples. Tie numerical claims and replacement figures to verified runs.
