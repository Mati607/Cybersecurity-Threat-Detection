<!-- Synthetic benchmark; written by experiments/joint_reports.py. -->
# Process `4D1DA8CD-3F6B-AB4F-CDD4-361FDEA121EC` (sh)

Surprisal 3.25, threshold 3.00: flagged.

## Evidence

| Event | Effect | Rarest token | Training processes with it | In training units |
|---|---|---|---|---|
| nginx FORK sh | 0.91 | `sh` | 6 | `10971460-8897-901C-6DE0-2E8E239994A0`, `045EB162-7F58-5A12-848C-F037706F117E` |
| sh MODIFY_FILE_ATTRIBUTES /tmp/download-1061 | 0.15 | `/tmp/download-1061` | 0 | none |

## Training units that make the evidence look normal

| Unit | Programs | Effect | Shared tokens |
|---|---|---|---|
| `10971460-8897-901C-6DE0-2E8E239994A0` | curl, nginx, sh | 0.202 | `sh`, `EVENT_MODIFY_FILE_ATTRIBUTES`, `nginx` |
| `045EB162-7F58-5A12-848C-F037706F117E` | curl, nginx, sh | 0.202 | `sh`, `EVENT_MODIFY_FILE_ATTRIBUTES`, `nginx` |
