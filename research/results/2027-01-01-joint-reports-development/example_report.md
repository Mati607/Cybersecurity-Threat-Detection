<!-- Synthetic benchmark; written by experiments/joint_reports.py. -->
# Process `4B9E0913-49E1-9B4D-61C6-68CE8D5D9790` (sh)

Surprisal 3.95, threshold 3.00: flagged.

## Evidence

| Event | Effect | Rarest token | Training processes with it | In training units |
|---|---|---|---|---|
| nginx FORK sh | 1.04 | `sh` | 3 | `5097BE87-168D-8BF9-96DE-79555E832D6C` |
| sh MODIFY_FILE_ATTRIBUTES /tmp/download-1001 | 0.25 | `/tmp/download-1001` | 0 | none |

## Training units that make the evidence look normal

| Unit | Programs | Effect | Shared tokens |
|---|---|---|---|
| `5097BE87-168D-8BF9-96DE-79555E832D6C` | curl, nginx, sh | 0.422 | `sh`, `EVENT_MODIFY_FILE_ATTRIBUTES`, `nginx` |
