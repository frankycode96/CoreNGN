using System;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Foundation;

namespace CoreNGN.UI.Desktop.Services;

/// <summary>
/// Ensures the CoreNGN Python daemon is healthy, delegating child process management
/// to <see cref="DaemonProcessManager"/> in <c>CoreNGN.UI.Foundation</c>.
/// </summary>
public static class BackendManager
{
    public const int DefaultPort = 8766;

    private static readonly DaemonProcessManager Manager = new(new DaemonLaunchOptions
    {
        ServiceDisplayName = "CoreNGN",
        PythonModule = "agent_bridge.cli",
        HealthEndpointPath = "/health",
        DefaultPort = DefaultPort,
        RootEnvironmentVariable = "CORENGN_ROOT",
        MarkerFiles = ["pyproject.toml"],
        MarkerDirectories = ["engine"],
        CanonicalFallbackRoots = BuildCanonicalFallbackRoots(),
        PythonPathRelativeDirs = [Path.Combine("engine", "src")],
        ArgumentsBuilder = static (_, uri) =>
        {
            var port = (uri.Port > 0 ? uri.Port : DefaultPort).ToString(CultureInfo.InvariantCulture);
            return ["-m", "agent_bridge.cli", "serve", "--port", port];
        }
    });

    private static string[] BuildCanonicalFallbackRoots()
    {
        var homeDir = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        return string.IsNullOrWhiteSpace(homeDir)
            ? ["/home/franco/Progetti/CoreNGN"]
            : [Path.Combine(homeDir, "Progetti", "CoreNGN"), "/home/franco/Progetti/CoreNGN"];
    }

    /// <summary>True when <see cref="BackendManager"/> spawned a child daemon process itself.</summary>
    public static bool IsSpawnedBySelf => Manager.IsSpawnedBySelf;

    /// <summary>
    /// Resolves the default daemon base URI from <c>CORENGN_DAEMON_URL</c>, <c>CORENGN_URL</c>,
    /// or <c>CORENGN_PORT</c> (defaulting to <c>http://127.0.0.1:8766</c>).
    /// </summary>
    public static Uri GetDefaultDaemonUri() => CoreNgnApiClient.ResolveDefaultBaseUri();

    public static Task<bool> EnsureRunningAsync(
        Uri? daemonUri = null,
        Action<string>? progressCallback = null,
        CancellationToken ct = default) =>
        Manager.EnsureRunningAsync(daemonUri ?? GetDefaultDaemonUri(), progressCallback, ct);

    public static string? FindPythonExecutable(string? root = null) =>
        Manager.FindPythonExecutable(root);

    public static string? FindMonorepoRoot() =>
        Manager.FindRepositoryRoot();

    public static void KillSpawnedDaemon() =>
        Manager.StopSpawnedDaemon();
}
