using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;

namespace CoreNGN.UI.Desktop.Services;

/// <summary>
/// Ensures the CoreNGN Python daemon is healthy, spawning it automatically
/// as a headless child process if not already running.
/// </summary>
public static class BackendManager
{
    private static Process? _spawnedProcess;

    public static async Task<bool> EnsureRunningAsync(
        Uri daemonUri,
        Action<string>? progressCallback = null,
        CancellationToken ct = default)
    {
        using var client = new HttpClient { Timeout = TimeSpan.FromSeconds(1) };
        var healthUrl = new Uri(daemonUri, "/health");

        // 1. Check if already alive
        progressCallback?.Invoke("Probing CoreNGN daemon at " + daemonUri.Authority + "...");
        if (await IsAliveAsync(client, healthUrl, ct).ConfigureAwait(false))
        {
            progressCallback?.Invoke("Daemon is online.");
            return true;
        }

        // 2. Discover local Python binary in monorepo
        progressCallback?.Invoke("Starting local CoreNGN engine...");
        var pythonPath = FindPythonExecutable();
        if (string.IsNullOrEmpty(pythonPath))
        {
            progressCallback?.Invoke("Local .venv not found — connecting in remote/standalone mode...");
            return false;
        }

        // 3. Spawn daemon headless child process
        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = pythonPath,
                Arguments = $"-m corengn.cli --port {daemonUri.Port} serve",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                WorkingDirectory = FindMonorepoRoot() ?? Environment.CurrentDirectory
            };

            var proc = new Process { StartInfo = startInfo };
            proc.Start();
            _spawnedProcess = proc;

            // Ensure child process is terminated when host exits
            AppDomain.CurrentDomain.ProcessExit += (_, _) => KillSpawnedDaemon();

            // 4. Poll health endpoint until online (up to 8 seconds)
            var deadline = DateTime.UtcNow.AddSeconds(8);
            while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
            {
                progressCallback?.Invoke($"Waiting for daemon initialization (port {daemonUri.Port})...");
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
            var res = await client.GetAsync(healthUrl, ct).ConfigureAwait(false);
            return res.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private static string? FindPythonExecutable()
    {
        var root = FindMonorepoRoot();
        if (root is null) return null;

        var venvPython = Path.Combine(root, ".venv", "bin", "python");
        if (File.Exists(venvPython)) return venvPython;

        var winPython = Path.Combine(root, ".venv", "Scripts", "python.exe");
        if (File.Exists(winPython)) return winPython;

        return null;
    }

    private static string? FindMonorepoRoot()
    {
        var current = AppContext.BaseDirectory;
        for (int i = 0; i < 6; i++)
        {
            if (File.Exists(Path.Combine(current, "pyproject.toml")) &&
                Directory.Exists(Path.Combine(current, "engine")))
            {
                return current;
            }
            var parent = Directory.GetParent(current);
            if (parent is null) break;
            current = parent.FullName;
        }
        return "/home/franco/Progetti2/CoreNGN";
    }

    public static void KillSpawnedDaemon()
    {
        try
        {
            if (_spawnedProcess is not null && !_spawnedProcess.HasExited)
            {
                _spawnedProcess.Kill(entireProcessTree: true);
                _spawnedProcess.Dispose();
                _spawnedProcess = null;
            }
        }
        catch
        {
            // Best effort cleanup on process exit
        }
    }
}
