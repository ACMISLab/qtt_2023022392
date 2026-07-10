# Troubleshooting

Keep this practical: **symptom → where to look → fastest next step**.

## “harness generation failed” in `report.md`

Where to look:
- `results/run_artifacts/<run_id>/report.md`
- `logs/run_<timestamp>_<id>.log` (JSONL)

Fast next steps (PowerShell):

```powershell
# Find the run_id in report.md, then search the corresponding log for errors
rg -n "error|exception|traceback|failed" logs\run_*.log
```

If artifacts are missing (only `report.md` and `context.json` exist), treat it as a diagnostics gap and improve the stage to persist:
- the failing exception message,
- the input that caused the failure,
- and any partial generated harness source.

## Remote compile/run failures

Where to look:
- `logs/run_<run_id>.log` for the recorded remote command preview / return code
- `config/config.yaml` `remote_execution.*`
- `remote/ssh_executor.py`, `validation/execution_engine.py`

Fast next step:
- Temporarily set `remote_execution.enabled: false` to confirm whether the failure is remote-only.

## LLM failures / 401 auth

Where to look:
- `config/config.yaml` (should reference `${SILICONFLOW_API_KEY}`)
- runtime env var `SILICONFLOW_API_KEY`

Fast next step:
```powershell
echo $env:SILICONFLOW_API_KEY
```

