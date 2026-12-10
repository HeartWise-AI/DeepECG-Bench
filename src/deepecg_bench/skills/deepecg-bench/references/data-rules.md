# Data rules

DeepECG-Bench is distributed by PhysioNet under credentialed access: each user is a credentialed PhysioNet user, has
completed the CITI "Data or Specimens Only Research" training and signs the data use agreement of the PhysioNet
Credentialed Health Data License 1.5.0 (`LICENSE.txt` in the dataset folder). The person who signed it holds the access;
you act for that person, on that person's machine.

## Why the rules exist

- The licence forbids sharing access to the data with anyone else and trying to identify any person or institution.
- Your context is sent to the provider of your model when you run in the cloud. A data file that you open, print or
  summarise from its rows is shared with that provider.
- PhysioNet's guidance on large language models (https://physionet.org/news/post/llm-responsible-use/): local models
  may be used; an online service only if it keeps no data, does not use the data for training and has no human review,
  and only when these practices can be verified. The person who signed the agreement is responsible for this.
- The benchmark is a held-out test set. Training, tuning or selection on it makes its scores meaningless. The dataset
  README and every WFDB header carry a canary string so that corpus builders can remove the files.

## The rules

1. Do not read the data. Never open, print or load into your context: the tables of the dataset folder
   (`metadata.csv`, `labels.csv`, `qa_pairs.*`, `record_list.csv`, `data_dictionary.csv` rows), the waveforms, the
   pages, or the per-item outputs of a real run (`runs/*/chunks/`, `native.parquet`, `predictions.parquet`,
   `answers*.parquet`, `results/*/qa_items.csv`, `results/*/diagnosis_classes.csv`, `*_items.parquet`). File names,
   sizes and the JSON of the commands are fine. The synthetic folder of `dry-run --keep` has no patient data: read it
   freely.
2. Do not send the data to an online service without confirmation. Before a run of a wrapper that calls an online API,
   and before `judge fill`, ask the user to confirm that the service keeps no data, does not train on it and has no
   human review. Record the answer in the wrapper's `card["data_handling"]` (for example
   `"api: <provider>, zero data retention confirmed by the user"`). Local models need no confirmation.
3. Do not train, fine-tune, tune hyperparameters, prompts or thresholds, select checkpoints, or calibrate on the
   benchmark. Fix decision thresholds without the benchmark data. Report the model's training data and any known
   patient overlap with the Montreal Heart Institute.
4. Share aggregates only. Commits, uploads, issues, pull requests and leaderboard folders hold summary tables only
   (`summary.csv`, `judge_summary.csv`, `lexical_summary.csv`, the folder of `card`). Never ECG- or question-level
   outputs, and never the canary string with data.
5. Ask the user for the dataset folder. Do not ask for PhysioNet credentials and do not download the data for anyone.

## What each command reads and sends

| Command | Reads | Sends off the machine |
|---|---|---|
| `doctor`, `dry-run`, `new-model`, `heads`, `skill` | the package; `doctor --data` counts and hashes the dataset | nothing |
| `render`, `run`, `collect`, `validate`, `evaluate`, `lexical`, `judge score`, `table`, `compare`, `card` | the dataset and the run outputs | nothing, except what the user's wrapper sends during `run` |
| `judge fill` | the answers and the dataset's questions and reference answers | the question texts, the model's answers and, for findings questions, the reference answers, to the judge model's provider (Fireworks, `FIREWORKS_API_KEY`) |
