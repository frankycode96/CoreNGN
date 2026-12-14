# CoreNGN refresh internals

Run from the CoreNGN checkout against an already-running local daemon:

```sh
python -m adapters.refresh.refresh --state-dir /path/to/private-data
```

The state directory must already exist and should be outside indexed repositories. Set `CORENGN_URL` and, if required, `CORENGN_TOKEN_FILE` as for the MCP adapter. Only indexed repositories from the daemon status that still fall under its configured roots are eligible. `--force` bypasses the unchanged check but still submits an incremental index. By default, refresh reconciles each job before submitting the next so it cannot evict its own jobs from the daemon's recent history. `--wait-timeout` sets the shared polling budget (default 30 seconds; HTTP requests and fingerprint scans have separate bounds). On timeout the job remains pending, and later submissions are deferred. `--no-wait` still records pending jobs without polling. A pending job is not a completion; a later run reconciles it from status.

## Fingerprint coverage

`fingerprint(root)` hashes Git HEAD, the symbolic branch (or detached state), staged paths/modes/blob IDs, and a conservative worktree inventory. It reads complete file contents, including ignored and untracked files, and hashes symlink text without traversing links. It also checks inherited Git/Graphify ignore files and the Git local/global excludes resolved in the refresh process. Non-Git roots, blocked or unsupported reads, changing inputs detected during the scan, and exceeded limits raise `FingerprintUnavailable`; no partial digest can be stored as proof of freshness.

The daemon's Graphify collector selects recognized source types, applies ignore/noise rules, requires containment, and filters secret names, empty/large files, and file count. The fingerprint intentionally covers more than that selection (the `.git` metadata directories are excluded). It can therefore trigger an unnecessary refresh and may exceed its scan budget in a large ignored tree. It does **not** fingerprint the daemon's extractor version, OS, or configuration: use a forced refresh after changing them or if the daemon runs with a different Git/ignore environment. This is not a filesystem snapshot; avoid concurrent workspace edits and recheck before certifying completed work.

## State contract

`locked_state(private_dir)` opens `refresh_state.json` under a nonblocking, process-scoped lock. The private directory must already exist on a local filesystem. POSIX requires owner-only permissions; configure the equivalent Windows ACL yourself. Closing the handle releases the OS lock; leave the lock file in place. The state record keeps completed fingerprints separate from pending job fingerprints. Mutate `state.entries` by scope and call `state.save()` while locked to replace the versioned JSON atomically. Do not mark an unconfirmed job completed.

## Schedule a daily refresh

These examples are for manual configuration. Replace every example path with an absolute path for the same non-admin account that can access the repositories and the daemon. The checkout must contain `adapters/refresh`, the Python interpreter must already be installed, and a trusted `git` executable must be on the scheduler's `PATH`. Keep the existing daemon running separately with `CORENGN_GRAPH_ROOTS` configured; none of these jobs starts or reconfigures it.

Create the state and log directory privately before scheduling: owner-only permissions (for example `0700`) on Linux/macOS, or an owner-only ACL on Windows. Keep it outside indexed repositories, version control, and cloud-sync folders. Restrict any token file and Windows launcher script to the same account. If the daemon requires authentication, configure only the **file path** in `CORENGN_TOKEN_FILE`; never put the bearer token in task arguments, unit or plist text, or logs. If it does not, leave `CORENGN_TOKEN_FILE` unset. Set `CORENGN_URL` to the actual HTTP loopback origin. Rotate or prune the private log files according to your retention needs.

### Windows: Task Scheduler

Save this as `C:\Users\operator\CoreNGN-private\refresh.ps1`. Use a script allowed by your PowerShell execution policy; do not bypass the policy.

```powershell
Set-Location -LiteralPath 'C:\Users\operator\src\CoreNGN' -ErrorAction Stop
$env:CORENGN_URL = 'http://127.0.0.1:8766'
$env:CORENGN_TOKEN_FILE = 'C:\Users\operator\CoreNGN-private\token'
& 'C:\Users\operator\src\CoreNGN\.venv\Scripts\python.exe' -m adapters.refresh.refresh `
    --state-dir 'C:\Users\operator\CoreNGN-private' --wait-timeout 30 `
    *>> 'C:\Users\operator\CoreNGN-private\refresh.log'
exit $LASTEXITCODE
```

Register a daily 03:15 task in Windows PowerShell under the intended user account. This example runs only while that account is signed in; Task Scheduler permissions still depend on local policy. For a daemon without authentication, remove the token-file assignment and ensure the task does not inherit that variable.

```powershell
$action = New-ScheduledTaskAction `
    -Execute 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' `
    -Argument '-NoProfile -NonInteractive -File "C:\Users\operator\CoreNGN-private\refresh.ps1"' `
    -WorkingDirectory 'C:\Users\operator\src\CoreNGN'
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -Daily -At '03:15'
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'CoreNGN Refresh' -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings
```

### Linux: systemd user timer

Place `corengn-refresh.service` and `corengn-refresh.timer` under the user's `~/.config/systemd/user/`. Remove the `CORENGN_TOKEN_FILE` environment line if authentication is disabled, and ensure the user manager does not supply an inherited value.

`corengn-refresh.service`:

```ini
[Unit]
Description=Refresh CoreNGN code graphs

[Service]
Type=oneshot
WorkingDirectory=/home/operator/src/CoreNGN
Environment=CORENGN_URL=http://127.0.0.1:8766
Environment=CORENGN_TOKEN_FILE=/home/operator/CoreNGN-private/token
UMask=0077
ExecStart=/home/operator/src/CoreNGN/.venv/bin/python -m adapters.refresh.refresh --state-dir /home/operator/CoreNGN-private --wait-timeout 30
StandardOutput=append:/home/operator/CoreNGN-private/refresh.log
StandardError=append:/home/operator/CoreNGN-private/refresh-error.log
```

`corengn-refresh.timer`:

```ini
[Unit]
Description=Daily CoreNGN graph refresh

[Timer]
OnCalendar=*-*-* 03:15:00
Persistent=true
Unit=corengn-refresh.service

[Install]
WantedBy=timers.target
```

After reviewing the files, reload the user manager with `systemctl --user daemon-reload` and enable the schedule with `systemctl --user enable --now corengn-refresh.timer`. The timer requires an active user manager, typically provided by the user's session; it does not configure lingering or start the CoreNGN daemon.

### macOS: launchd user agent

Save as `/Users/operator/Library/LaunchAgents/io.corengn.refresh.plist`. Remove the `CORENGN_TOKEN_FILE` key and its value if authentication is disabled, and ensure that variable is not inherited.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>io.corengn.refresh</string>
    <key>WorkingDirectory</key><string>/Users/operator/src/CoreNGN</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Users/operator/src/CoreNGN/.venv/bin/python</string>
        <string>-m</string><string>adapters.refresh.refresh</string>
        <string>--state-dir</string><string>/Users/operator/CoreNGN-private</string>
        <string>--wait-timeout</string><string>30</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>CORENGN_URL</key><string>http://127.0.0.1:8766</string>
        <key>CORENGN_TOKEN_FILE</key><string>/Users/operator/CoreNGN-private/token</string>
    </dict>
    <key>StartCalendarInterval</key>
    <dict><key>Hour</key><integer>3</integer><key>Minute</key><integer>15</integer></dict>
    <key>Umask</key><integer>63</integer>
    <key>StandardOutPath</key><string>/Users/operator/CoreNGN-private/refresh.log</string>
    <key>StandardErrorPath</key><string>/Users/operator/CoreNGN-private/refresh-error.log</string>
</dict>
</plist>
```

`Umask` is decimal `63` (octal `077`). After reviewing the plist, load it from the logged-in user's GUI session with `launchctl bootstrap "gui/$(id -u)" /Users/operator/Library/LaunchAgents/io.corengn.refresh.plist`.
