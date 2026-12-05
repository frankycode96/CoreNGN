using System.Diagnostics;
using System.Globalization;

namespace CoreNGN.UI.Foundation;

/// <summary>
/// Configuration options for discovering, spawning, health-probing, and terminating a local Python daemon.
/// </summary>
public sealed record DaemonLaunchOptions
{
    public required string ServiceDisplayName { get; init; }
    public required string PythonModule { get; init; }
    public string HealthEndpointPath { get; init; } = "/health";
    public int DefaultPort { get; init; } = 8766;
    public string? RootEnvironmentVariable { get; init; }
    public IReadOnlyList<string> MarkerFiles { get; init; } = ["pyproject.toml"];
    public IReadOnlyList<string> MarkerDirectories { get; init; } = [];
    public IReadOnlyList<string> CanonicalFallbackRoots { get; init; } = [];
    public IReadOnlyList<string> PythonPathRelativeDirs { get; init; } = [];
    public Func<string, Uri, IReadOnlyList<string>>? ArgumentsBuilder { get; init; }
    public TimeSpan HealthProbeTimeout { get; init; } = TimeSpan.FromSeconds(1);
    public TimeSpan StartupDeadline { get; init; } = TimeSpan.FromSeconds(8);
    public TimeSpan PollInterval { get; init; } = TimeSpan.FromMilliseconds(250);
}

/// <summary>
/// Safe child daemon lifecycle manager using <see cref="ProcessStartInfo.ArgumentList"/>,
/// asynchronous <c>StandardOutput</c>/<c>StandardError</c> draining, dynamic repository root discovery
/// via configurable marker files, health-check polling, and <c>_spawnedBySelf</c> tracking with
/// SIGTERM-first graceful shutdown before <c>Kill(entireProcessTree: true)</c>.
/// </summary>
public sealed class DaemonProcessManager
{
    private readonly DaemonLaunchOptions _options;
    private readonly object _processLock = new();
    private Process? _spawnedProcess;
    private bool _spawnedBySelf;

    public DaemonProcessManager(DaemonLaunchOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _options = options;
    }

    /// <summary>True when this manager spawned a child daemon process itself that is still running.</summary>
    public bool IsSpawnedBySelf
    {
        get
        {
            lock (_processLock)
                return _spawnedBySelf && _spawnedProcess is { HasExited: false };
        }
    }

    public string? FindRepositoryRoot(string? baseDirectoryOverride = null, string? currentDirectoryOverride = null) =>
        FindRepositoryRoot(_options, baseDirectoryOverride, currentDirectoryOverride);

    public string? FindPythonExecutable(string? root = null) =>
        ResolvePythonExecutable(root ?? FindRepositoryRoot());

    public ProcessStartInfo BuildProcessStartInfo(string pythonExecutable, string workingDirectory, Uri daemonUri) =>
        BuildProcessStartInfo(_options, pythonExecutable, workingDirectory, daemonUri);

    /// <summary>
    /// Discovers the repository root dynamically by checking the configured environment variable,
    /// walking up from <see cref="AppContext.BaseDirectory"/> and <see cref="Directory.GetCurrentDirectory"/>,
    /// and checking configured canonical fallback roots under <c>/home/franco/Progetti</c>.
    /// </summary>
    public static string? FindRepositoryRoot(
        DaemonLaunchOptions options,
        string? baseDirectoryOverride = null,
        string? currentDirectoryOverride = null)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (!string.IsNullOrWhiteSpace(options.RootEnvironmentVariable))
        {
            var envRoot = Environment.GetEnvironmentVariable(options.RootEnvironmentVariable);
            if (!string.IsNullOrWhiteSpace(envRoot) && MatchesRootMarkers(envRoot, options))
                return Path.GetFullPath(envRoot);
        }

        var fromBase = WalkUpForRoot(baseDirectoryOverride ?? AppContext.BaseDirectory, options);
        if (fromBase is not null)
            return fromBase;

        var fromCwd = WalkUpForRoot(currentDirectoryOverride ?? Directory.GetCurrentDirectory(), options);
        if (fromCwd is not null)
            return fromCwd;

        foreach (var candidate in options.CanonicalFallbackRoots)
        {
            if (!string.IsNullOrWhiteSpace(candidate) && MatchesRootMarkers(candidate, options))
                return Path.GetFullPath(candidate);
        }

        return null;
    }

    public static bool MatchesRootMarkers(string? path, DaemonLaunchOptions options)
    {
        if (string.IsNullOrWhiteSpace(path) || !Directory.Exists(path))
            return false;

        foreach (var dir in options.MarkerDirectories)
        {
            if (!Directory.Exists(Path.Combine(path, dir)))
                return false;
        }

        if (options.MarkerFiles.Count > 0)
        {
            bool anyFileFound = false;
            foreach (var file in options.MarkerFiles)
            {
                if (File.Exists(Path.Combine(path, file)))
                {
                    anyFileFound = true;
                    break;
                }
            }

            if (!anyFileFound && options.MarkerDirectories.Count == 0)
                return false;
        }

        return true;
    }

    private static string? WalkUpForRoot(string? startDirectory, DaemonLaunchOptions options)
    {
        if (string.IsNullOrWhiteSpace(startDirectory))
            return null;

        var current = startDirectory;
        for (int i = 0; i < 8; i++)
        {
            if (MatchesRootMarkers(current, options))
                return Path.GetFullPath(current);

            var parent = Directory.GetParent(current);
            if (parent is null)
                break;
            current = parent.FullName;
        }

        return null;
    }

    public static string? ResolvePythonExecutable(string? repoRoot)
    {
        if (string.IsNullOrWhiteSpace(repoRoot))
            return null;

        var venvPython = Path.Combine(repoRoot, ".venv", "bin", "python");
        if (File.Exists(venvPython))
            return venvPython;

        var winPython = Path.Combine(repoRoot, ".venv", "Scripts", "python.exe");
        if (File.Exists(winPython))
            return winPython;

        return null;
    }

    /// <summary>
    /// Builds a <see cref="ProcessStartInfo"/> populating <see cref="ProcessStartInfo.ArgumentList"/>
    /// (never shell string interpolation) and configuring redirected stdout/stderr and <c>PYTHONPATH</c>.
    /// </summary>
    public static ProcessStartInfo BuildProcessStartInfo(
        DaemonLaunchOptions options,
        string pythonExecutable,
        string workingDirectory,
        Uri daemonUri)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(pythonExecutable);
        ArgumentException.ThrowIfNullOrWhiteSpace(workingDirectory);
        ArgumentNullException.ThrowIfNull(daemonUri);

        var startInfo = new ProcessStartInfo
        {
            FileName = pythonExecutable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = workingDirectory
        };

        IReadOnlyList<string> args;
        if (options.ArgumentsBuilder is not null)
        {
            args = options.ArgumentsBuilder(workingDirectory, daemonUri);
        }
        else
        {
            var port = (daemonUri.Port > 0 ? daemonUri.Port : options.DefaultPort).ToString(CultureInfo.InvariantCulture);
            var host = string.IsNullOrWhiteSpace(daemonUri.Host) ? "127.0.0.1" : daemonUri.Host;
            args = ["-m", options.PythonModule, "serve", "--host", host, "--port", port];
        }

        foreach (var arg in args)
        {
            startInfo.ArgumentList.Add(arg);
        }

        if (options.PythonPathRelativeDirs.Count > 0)
        {
            var pyPaths = new List<string>();
            foreach (var rel in options.PythonPathRelativeDirs)
            {
                var candidate = Path.Combine(workingDirectory, rel);
                if (Directory.Exists(candidate))
                    pyPaths.Add(candidate);
            }

            if (pyPaths.Count > 0)
            {
                var existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH");
                var joined = string.Join(Path.PathSeparator, pyPaths);
                startInfo.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPyPath)
                    ? joined
                    : $"{joined}{Path.PathSeparator}{existingPyPath}";
            }
        }

        return startInfo;
    }

    public async Task<bool> EnsureRunningAsync(
        Uri daemonUri,
        Action<string>? progressCallback = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(daemonUri);

        using var client = new HttpClient { Timeout = _options.HealthProbeTimeout };
        var healthUrl = new Uri(daemonUri, _options.HealthEndpointPath);

        progressCallback?.Invoke($"Probing {_options.ServiceDisplayName} daemon at {daemonUri.Authority}...");
        if (await IsAliveAsync(client, healthUrl, ct).ConfigureAwait(false))
        {
            lock (_processLock)
            {
                _spawnedBySelf = false;
            }
            progressCallback?.Invoke($"{_options.ServiceDisplayName} daemon is online.");
            return true;
        }

        progressCallback?.Invoke($"Starting local {_options.ServiceDisplayName} engine...");
        var root = FindRepositoryRoot();
        var pythonPath = FindPythonExecutable(root);
        if (string.IsNullOrEmpty(pythonPath))
        {
            progressCallback?.Invoke("Local .venv not found — connecting in remote/standalone mode...");
            return false;
        }

        try
        {
            var workDir = root ?? Directory.GetCurrentDirectory();
            var startInfo = BuildProcessStartInfo(pythonPath, workDir, daemonUri);
            var port = daemonUri.Port > 0 ? daemonUri.Port : _options.DefaultPort;

            var proc = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true
            };

            // Drain StandardOutput and StandardError asynchronously so the child never deadlocks on a full pipe buffer.
            proc.OutputDataReceived += static (_, _) => { };
            proc.ErrorDataReceived += static (_, _) => { };

            if (!proc.Start())
            {
                proc.Dispose();
                return false;
            }

            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();

            lock (_processLock)
            {
                _spawnedProcess = proc;
                _spawnedBySelf = true;
            }

            AppDomain.CurrentDomain.ProcessExit += (_, _) => StopSpawnedDaemon();

            var deadline = DateTime.UtcNow.Add(_options.StartupDeadline);
            while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
            {
                progressCallback?.Invoke($"Waiting for {_options.ServiceDisplayName} initialization (port {port})...");
                if (await IsAliveAsync(client, healthUrl, ct).ConfigureAwait(false))
                {
                    progressCallback?.Invoke($"{_options.ServiceDisplayName} ready.");
                    return true;
                }
                await Task.Delay(_options.PollInterval, ct).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            progressCallback?.Invoke($"Auto-start fallback: {ex.Message}");
        }

        return false;
    }

    public static async Task<bool> IsAliveAsync(HttpClient client, Uri healthUrl, CancellationToken ct = default)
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

    /// <summary>
    /// Stops the daemon process gracefully (SIGTERM first, then SIGKILL fallback after timeout)
    /// ONLY if this manager spawned it directly. Never kills an externally managed daemon.
    /// </summary>
    public void StopSpawnedDaemon()
    {
        Process? proc;
        lock (_processLock)
        {
            if (!_spawnedBySelf || _spawnedProcess is null)
                return;

            proc = _spawnedProcess;
            _spawnedProcess = null;
            _spawnedBySelf = false;
        }

        TerminateProcessGracefully(proc);
    }

    public static void TerminateProcessGracefully(Process proc, int gracefulWaitMs = 2000)
    {
        ArgumentNullException.ThrowIfNull(proc);
        try
        {
            if (!proc.HasExited)
            {
                TrySendGracefulTerm(proc);

                if (!proc.WaitForExit(gracefulWaitMs))
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(1000);
                }
            }
        }
        catch
        {
            // Best-effort cleanup on shutdown
        }
        finally
        {
            try
            {
                proc.Dispose();
            }
            catch
            {
                // Ignore disposal exceptions
            }
        }
    }

    public static void TrySendGracefulTerm(Process proc)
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
            // Fall through to WaitForExit / Kill(entireProcessTree: true)
        }
    }
}
