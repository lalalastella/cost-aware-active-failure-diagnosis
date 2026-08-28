# A4 Qwen 9B Controlled-Retrieval Experiment: Windows Runbook

## Purpose

This runbook explains how to run the Qwen 9B portion of the A4 controlled-retrieval
experiment on Windows. Stella runs the corresponding Qwen 2B experiment separately.

The experiment evaluates 32 clean held-out scenarios under seven retrieval
conditions. It reuses the 64 canonical predictions for `none` and `natural_top3`,
then performs only 160 new inferences for the five missing controlled conditions.

## Frozen configuration

Do not modify these values:

| Field | Required value |
| --- | --- |
| Git branch | `stella/research-expansion` |
| Runner commit | `9a71a37` or a later commit containing the same A4 protocol |
| Model | `qwen3.5:9b` |
| Seed | `175` (runner default) |
| Context window | `4096` (runner default) |
| Prediction limit | `512` (runner default) |
| Canonical session | `full_run_qwen3.5-9b_20260823T022136Z` |
| New inference count | `160` |
| Strict validation | Required |

Do not change the prompt, model tag, controlled contexts, seed, context order, or
generation settings. Any such change would make the 2B/9B comparison incompatible.

## 1. Open the existing repository

Use PowerShell or Anaconda Prompt and enter the repository directory:

```powershell
cd "C:\Users\YOUR_NAME\Desktop\cost-aware-active-failure-diagnosis"
```

Check for local work before switching branches:

```powershell
git status
```

If this reports personal uncommitted changes, do not delete or reset them. Save them
or ask Stella before continuing.

## 2. Check out the expansion branch

For the first checkout:

```powershell
git fetch origin
git switch --track origin/stella/research-expansion
```

If the local branch already exists:

```powershell
git switch stella/research-expansion
git pull
```

Verify the checkout:

```powershell
git branch --show-current
git log -1 --oneline
```

The branch must be `stella/research-expansion`. The history must contain commit
`9a71a37 Add resumable controlled RAG runner`.

## 3. Verify the canonical 9B session

The raw session is intentionally excluded from Git. It must already exist locally at:

```text
output\llm-experiments\full_run_qwen3.5-9b_20260823T022136Z
```

Check it:

```powershell
Test-Path "output\llm-experiments\full_run_qwen3.5-9b_20260823T022136Z"
Get-ChildItem "output\llm-experiments\full_run_qwen3.5-9b_20260823T022136Z"
```

`Test-Path` must return `True`. The directory should contain `fold_0` through
`fold_3`, `session-manifest.json`, and aggregate summary files. If it is missing,
restore the original session before continuing; it does not need to be rerun.

## 4. Verify Ollama and the model

```powershell
ollama list
```

The installed-model list must contain `qwen3.5:9b`. If it is absent:

```powershell
ollama pull qwen3.5:9b
```

Optional smoke check:

```powershell
ollama run qwen3.5:9b "Reply with OK only."
```

Exit the interactive model with `Ctrl+D`. Keep Ollama available during the formal
run and prevent the Windows machine from sleeping.

## 5. Run preflight validation

Use the single-line command to avoid PowerShell line-continuation issues:

```powershell
python scripts/run_controlled_rag_experiments.py --model qwen3.5:9b --source-session "output/llm-experiments/full_run_qwen3.5-9b_20260823T022136Z" --dry-run
```

The output must report:

```text
model: qwen3.5:9b
query_count: 32
reused_prediction_count: 64
new_inference_count: 160
```

If preflight fails or the counts differ, stop and send the complete error to Stella.
Do not bypass the check or change the code to force it through.

## 6. Run the formal experiment

```powershell
python scripts/run_controlled_rag_experiments.py --model qwen3.5:9b --source-session "output/llm-experiments/full_run_qwen3.5-9b_20260823T022136Z" --strict
```

The terminal may remain quiet during inference. This is expected. The runner writes
one checkpoint after each prediction. If the process, terminal, or computer is
interrupted, rerun the exact same command; completed predictions will be reused.

The five new conditions run in this order:

1. `natural_top2`
2. `gold_only`
3. `hard_only`
4. `gold_plus_hard`
5. `random_distractors`

## 7. Monitor progress

Open a second PowerShell window in the repository and list the result files:

```powershell
Get-ChildItem "output\research\phase-2-runs\qwen3.5-9b\*.json"
```

Check the number of completed predictions in the current condition:

```powershell
((Get-Content "output\research\phase-2-runs\qwen3.5-9b\natural_top2.json" -Raw | ConvertFrom-Json)).Count
```

Each new-condition file should eventually contain 32 predictions.

## 8. Validate completion

After the formal command exits successfully:

```powershell
Get-Content "output\research\phase-2-runs\qwen3.5-9b\validation.json"
```

Required validation outcome:

```json
{
  "status": "validated",
  "condition_count": 7,
  "query_count": 32,
  "result_count": 224,
  "prediction_error_count": 0
}
```

The run is incomplete if a condition has fewer than 32 predictions, the total is
not 224, an error is present, or the validation status is not `validated`.

## 9. Package the results

Only the final JSON artifacts are needed. Do not include the cache:

```powershell
Compress-Archive -Path "output\research\phase-2-runs\qwen3.5-9b\*.json" -DestinationPath "$HOME\Desktop\qwen3.5-9b-A4-results.zip" -Force
```

Send `qwen3.5-9b-A4-results.zip` to Stella. It should contain:

- `none.json`
- `natural_top3.json`
- `natural_top2.json`
- `gold_only.json`
- `hard_only.json`
- `gold_plus_hard.json`
- `random_distractors.json`
- `manifest.json`
- `audits.json`
- `validation.json`

Do not send the cache, modify the result files, rerun the canonical 9B session, or
commit/push the generated output unless Stella specifically requests it.

## Troubleshooting boundary

Stop and send the full terminal output to Stella if any of the following occurs:

- the canonical session cannot be found;
- the model tag differs from `qwen3.5:9b`;
- dry-run counts differ from 32 queries, 64 reused, and 160 new;
- a strict run reports a prediction error;
- `validation.json` is missing or fails its required contract.

