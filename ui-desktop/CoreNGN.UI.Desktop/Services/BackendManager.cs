using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Desktop.Services;

/// <summary>
/// Ensures the CoreNGN Python daemon is healthy, spawning it automatically
/// as a headless child process if not already running.
/// Only terminates the daemon on shutdown if this manager spawned it directly.
/// </summary>
public static class BackendManager
{
    public const int DefaultPort = 8766;

    private static readonly object ProcessLock = new();
    private static Process? _spawnedProcess;
    private static bool _spawnedBySelf;

    /// <summary>True when <see cref="BackendManager"/> spawned a child daemon process itself.</summary>
    public static bool IsSpawnedBySelf
    {
        get
        {
            lock (ProcessLock)
                return _spawnedBySelf && _spawnedProcess is { HasExited: false };
        }
    }

    /// <summary>
    /// Resolves the default daemon base URI from <c>CORENGN_DAEMON_URL</c>, <c>CORENGN_URL</c>,
    /// or <c>CORENGN_PORT</c> (defaulting to <c>http://127.0.0.1:8766</c>).
    /// </summary>
    public static Uri GetDefaultDaemonUri() => CoreNgnApiClient.ResolveDefaultBaseUri();

    public static async Task<bool> EnsureRunningAsync(
        Uri? daemonUri = null,
        Action<string>? progressCallback = null,
        CancellationToken ct = default)
    {
        var targetUri = daemonUri ?? GetDefaultDaemonUri();
        using var client = new HttpClient { Timeout = TimeSpan.FromSeconds(1) };
        var healthUrl = new Uri(targetUri, "/health");

        // 1. Check if already alive (e.g. systemd user service corengn-daemon.service on :8766)
        progressCallback?.Invoke("Probing CoreNGN daemon at " + targetUri.Authority + "...");
        if (await IsAliveAsync(client, healthUrl, ct).ConfigureAwait(false))
        {
            lock (ProcessLock)
            {
                _spawnedBySelf = false;
            }
            progressCallback?.Invoke("Daemon is online.");
            return true;
        }

        // 2. Discover local Python binary in monorepo
        progressCallback?.Invoke("Starting local CoreNGN engine...");
        var root = FindMonorepoRoot();
        var pythonPath = FindPythonExecutable(root);
        if (string.IsNullOrEmpty(pythonPath))
        {
            progressCallback?.Invoke("Local .venv not found — connecting in remote/standalone mode...");
            return false;
        }

        // 3. Spawn daemon headless child process using ArgumentList and async stdout/stderr draining
        try
        {
            var workDir = root ?? Directory.GetCurrentDirectory();
            var portString = (targetUri.Port > 0 ? targetUri.Port : DefaultPort).ToString(CultureInfo.InvariantCulture);

            var startInfo = new ProcessStartInfo
            {
                FileName = pythonPath,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                WorkingDirectory = workDir
            };

            startInfo.ArgumentList.Add("-m");
            startInfo.ArgumentList.Add("agent_bridge.cli");
            startInfo.ArgumentList.Add("serve");
            startInfo.ArgumentList.Add("--port");
            startInfo.ArgumentList.Add(portString);

            var engineSrc = Path.Combine(workDir, "engine", "src");
            if (Directory.Exists(engineSrc))
            {
                var existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH");
                startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPyPath)
                    ? engineSrc
                    : $"{engineSrc}{Path.PathSeparator}{existingPyPath}";
            }

            var proc = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true
            };

            // Drain StandardOutput and StandardError asynchronously so the child never deadlocks on a full 64KB OS pipe buffer.
            proc.OutputDataReceived += static (_, _) => { };
            proc.ErrorDataReceived += static (_, _) => { };

            if (!proc.Start())
            {
                proc.Dispose();
                return false;
            }

            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();

            lock (ProcessLock)
            {
                _spawnedProcess = proc;
                _spawnedBySelf = true;
            }

            // Ensure child process is terminated gracefully when host exits
            AppDomain.CurrentDomain.ProcessExit += static (_, _) => KillSpawnedDaemon();

            // 4. Poll health endpoint until online (up to 8 seconds)
            var deadline = DateTime.UtcNow.AddSeconds(8);
            while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
            {
                progressCallback?.Invoke($"Waiting for daemon initialization (port {portString})...");
                if (await IsAliveAsync(client, healthUrl, ct).ConfigureAwait(false))
                {
                    progressCallback?.Invoke("CoreNGN Exobrain ready.");
                    return true;
                }
                await Task.Delay(250, ct).ConfigureAwait(false);
            }
        }
        catch (Exception ex)
        {
            progressCallback?.Invoke($"Auto-start fallback: {ex.Message}");
        }

        return false;
    }

    private static async Task<bool> IsAliveAsync(HttpClient client, Uri healthUrl, CancellationToken ct)
    {
        try
        {
            using var res = await client.GetAsync(healthUrl, ct).ConfigureAwait(false);
            return res.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    public static string? FindPythonExecutable(string? root = null)
    {
        var repoRoot = root ?? FindMonorepoRoot();
        if (repoRoot is null) return null;

        var venvPython = Path.Combine(repoRoot, ".venv", "bin", "python");
        if (File.Exists(venvPython)) return venvPython;

        var winPython = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
        if (File.Exists(winPython)) return winPython;

        return null;
    }

    /// <summary>
    /// Discovers the CoreNGN repository root dynamically by checking <c>CORENGN_ROOT</c>,
    /// walking up from <see cref="AppContext.BaseDirectory"/> and <see cref="Directory.GetCurrentDirectory"/>,
    /// and checking the canonical path <c>/home/franco/Progetti/CoreNGN</c>.
    /// </summary>
    public static string? FindMonorepoRoot()
    {
        var envRoot = Environment.GetEnvironmentVariable("CORENGN_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot) && IsMonorepoRoot(envRoot))
            return Path.GetFullPath(envRoot);

        var fromBaseDir = WalkUpForRoot(AppContext.BaseDirectory);
        if (fromBaseDir is not null)
            return fromBaseDir;

        var fromCwd = WalkUpForRoot(Directory.GetCurrentDirectory());
        if (fromCwd is not null)
            return fromCwd;

        var homeDir = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(homeDir))
        {
            var candidate = Path.Combine(homeDir, "Progetti", "CoreNGN");
            if (IsMonorepoRoot(candidate))
                return candidate;
        }

        const string canonicalPath = "/home/franco/Progetti/CoreNGN";
        if (IsMonorepoRoot(canonicalPath))
            return canonicalPath;

        return null;
    }

    private static string? WalkUpForRoot(string? startDirectory)
    {
        if (string.IsNullOrWhiteSpace(startDirectory))
            return null;

        var current = startDirectory;
        for (int i = 0; i < 8; i++)
        {
            if (IsMonorepoRoot(current))
                return current;

            var parent = Directory.GetParent(current);
            if (parent is null)
                break;
            current = parent.FullName;
        }

        return null;
    }

    private static bool IsMonorepoRoot(string path) =>
        Directory.Exists(path) &&
        (File.Exists(Path.Combine(path, "pyproject.toml")) || Directory.Exists(Path.Combine(path, "engine"))) &&
        Directory.Exists(Path.Combine(path, "engine"));

    /// <summary>
    /// Stops the daemon process gracefully (SIGTERM first, then SIGKILL fallback after timeout)
    /// ONLY if <see cref="BackendManager"/> spawned it directly. Never kills an externally managed daemon.
    /// </summary>
    public static void KillSpawnedDaemon()
    {
        Process? proc;
        lock (ProcessLock)
        {
            if (!_spawnedBySelf || _spawnedProcess is null)
                return;

            proc = _spawnedProcess;
            _spawnedProcess = null;
            _spawnedBySelf = false;
        }

        try
        {
            if (!proc.HasExited)
            {
                TrySendGracefulTerm(proc);

                if (!proc.WaitForExit(2000))
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(1000);
                }
            }
        }
        catch
        {
            // Best effort cleanup on process exit
        }
        finally
        {
            try
            {
                proc.Dispose();
            }
            catch
            {
                // Ignore disposal errors
            }
        }
    }

    private static void TrySendGracefulTerm(Process proc)
    {
        try
        {
            if (!OperatingSystem.IsWindows())
            {
                var killInfo = new ProcessStartInfo
                {
                    FileName = "kill",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                killInfo.ArgumentList.Add("-TERM");
                killInfo.ArgumentList.Add(proc.Id.ToString(CultureInfo.InvariantCulture));

                using var killProc = Process.Start(killInfo);
                killProc?.WaitForExit(1000);
            }
            else
            {
                proc.CloseMainWindow();
            }
        }
        catch
        {
            // Fall through to WaitForExit / Kill fallback
        }
    }
}
