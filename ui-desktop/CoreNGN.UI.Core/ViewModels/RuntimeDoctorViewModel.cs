using System.Net.Http;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.Models;
namespace CoreNGN.UI.Core.ViewModels;

/// <summary>
/// Runtime Doctor tab: daemon health monitoring, live telemetry gauges (SSE), local LLM ping
/// (<c>GET {llmBaseUrl}/models</c>, 3s timeout) and the context budget bar.
/// </summary>
public partial class RuntimeDoctorViewModel : ObservableObject, IDisposable
{
    private readonly ICoreNgnApiClient _client;
    private readonly HttpClient? _llmHttp;

    // ------------------------------------------------------------------
    // Health (GET /health, polled every 5s)
    // ------------------------------------------------------------------

    /// <summary>"ok" | "degraded" | "unhealthy", or the last error message when unreachable.</summary>
    [ObservableProperty]
    private string _daemonStatus = "";

    [ObservableProperty]
    private string _version = "";

    [ObservableProperty]
    private double _uptimeSeconds;

    [ObservableProperty]
    private int _fsmMachinesLoaded;

    [ObservableProperty]
    private int _activeSessions;

    /// <summary>SQLite WAL verification ("WAL").</summary>
    [ObservableProperty]
    private string? _walStatus;

    /// <summary>Zero-VRAM invariant: bytes of VRAM used by the daemon (always 0).</summary>
    [ObservableProperty]
    private long _vramBytesUsed;

    // ------------------------------------------------------------------
    // Telemetry gauges (/telemetry/stream SSE)
    // ------------------------------------------------------------------

    /// <summary>CPU utilization percentage in [0, 100].</summary>
    [ObservableProperty]
    private double _cpuPercent;

    /// <summary>RSS memory bytes.</summary>
    [ObservableProperty]
    private long _memoryBytes;

    /// <summary>Macro-FSM transitions per second.</summary>
    [ObservableProperty]
    private double _fsmTransitionsPerSec;

    /// <summary>P50 recall latency in ms.</summary>
    [ObservableProperty]
    private double _recallLatencyMsP50;

    /// <summary>P99 recall latency in ms.</summary>
    [ObservableProperty]
    private double _recallLatencyMsP99;

    /// <summary>Error rate in [0, 1].</summary>
    [ObservableProperty]
    private double _errorRate;

    // ------------------------------------------------------------------
    // Local LLM ping (GET {llmBaseUrl}/models, 3s timeout)
    // ------------------------------------------------------------------

    /// <summary>"online" | "offline" | the last error message.</summary>
    [ObservableProperty]
    private string _llmStatus = "";

    /// <summary>Number of models advertised by the local LLM endpoint (0 when offline).</summary>
    [ObservableProperty]
    private int _llmModelCount;

    // ------------------------------------------------------------------
    // Context budget bar (< 300 token ceiling)
    // ------------------------------------------------------------------

    /// <summary>Estimated tokens currently reserved for context injection.</summary>
    [ObservableProperty]
    private int _contextTokensUsed;

    /// <summary>Token ceiling (strictly &lt;300, i.e. 299).</summary>
    public const int ContextTokenCeiling = 299;

    /// <summary>Budget bar fill ratio in [0, 1].</summary>
    public double ContextBudgetPercent =>
        ContextTokensUsed == 0 ? 0 : Math.Min(1.0, (double)ContextTokensUsed / ContextTokenCeiling);

    // ------------------------------------------------------------------
    // Commands & lifecycle
    // ------------------------------------------------------------------

    public IAsyncRelayCommand RefreshHealthCommand { get; }
    public IAsyncRelayCommand PingLlmCommand { get; }

    private readonly CancellationTokenSource _monitorCts = new();

    /// <param name="client">CoreNGN daemon client (health + telemetry).</param>
    /// <param name="llmBaseUrl">Optional local LLM base address (e.g. http://127.0.0.1:8080); null disables the ping.</param>
    public RuntimeDoctorViewModel(ICoreNgnApiClient client, string? llmBaseUrl = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));

        if (!string.IsNullOrWhiteSpace(llmBaseUrl))
            _llmHttp = new HttpClient { BaseAddress = new Uri(llmBaseUrl), Timeout = TimeSpan.FromSeconds(3) };

        RefreshHealthCommand = new AsyncRelayCommand(() => CheckHealthAsync(), CanExecute);
        PingLlmCommand = new AsyncRelayCommand(PingLocalLlmAsync, CanExecute);
    }

    private bool CanExecute() => !IsBusy;

    [ObservableProperty]
    private bool _isBusy;

    /// <summary>Starts the 5s health poll and the telemetry SSE pump. Idempotent.</summary>
    public void StartMonitoring()
    {
        if (_monitorCts.IsCancellationRequested)
            return;

        _ = MonitorAsync();
    }

    /// <summary>Fetches one health snapshot from the daemon.</summary>
    public async Task CheckHealthAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        try
        {
            var health = await _client.GetHealthAsync(cancellationToken).ConfigureAwait(false);
            DaemonStatus = health.Status;
            Version = health.Version;
            UptimeSeconds = health.UptimeSeconds;
            FsmMachinesLoaded = health.FsmMachinesLoaded;
            ActiveSessions = health.ActiveSessions;
            WalStatus = health.WalStatus;
            VramBytesUsed = health.VramBytesUsed;
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            DaemonStatus = $"unreachable: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Consumes the telemetry SSE stream, updating gauges on each frame.</summary>
    public async Task ConsumeTelemetryAsync(CancellationToken cancellationToken)
    {
        await foreach (var metrics in _client.TelemetryStream(cancellationToken).ConfigureAwait(false))
        {
            CpuPercent = metrics.CpuPercent;
            MemoryBytes = metrics.MemoryBytes;
            FsmTransitionsPerSec = metrics.FsmTransitionsPerSec;
            RecallLatencyMsP50 = metrics.RecallLatencyMsP50;
            RecallLatencyMsP99 = metrics.RecallLatencyMsP99;
            ErrorRate = metrics.ErrorRate;
        }
    }

    /// <summary>
    /// Pings the local LLM endpoint (<c>GET /models</c>) with a 3s timeout.
    /// Reports online/offline and, when parseable, the advertised model count.
    /// </summary>
    public async Task PingLocalLlmAsync(CancellationToken cancellationToken = default)
    {
        if (_llmHttp is null)
        {
            LlmStatus = "not configured";
            return;
        }

        try
        {
            using var response = await _llmHttp.GetAsync("/models", HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
                throw new HttpRequestException($"HTTP {(int)response.StatusCode}");

            LlmStatus = "online";
            LlmModelCount = CountModels(await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false));
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            LlmStatus = $"offline: {ex.Message}";
            LlmModelCount = 0;
        }
    }
    private async Task MonitorAsync()
    {
        while (!_monitorCts.IsCancellationRequested)
        {
            try
            {
                await CheckHealthAsync(_monitorCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (_monitorCts.IsCancellationRequested)
            {
                return; // app shutting down.
            }

            try
            {
                await Task.Delay(TimeSpan.FromSeconds(5), _monitorCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (_monitorCts.IsCancellationRequested)
            {
                return; // app shutting down.
            }
        }
    }
    private static int CountModels(string body)
    {
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(body);
            var root = doc.RootElement;

            if (root.ValueKind == System.Text.Json.JsonValueKind.Array)
                return root.GetArrayLength();

            if (root.TryGetProperty("data", out var data) && data.ValueKind == System.Text.Json.JsonValueKind.Array)
                return data.GetArrayLength();
        }
        catch
        {
            // Non-JSON body: treat as online with unknown count.
        }

        return 0;
    }

    /// <summary>Stops the periodic health poll and telemetry pump.</summary>
    public void StopMonitoring() => _monitorCts.Cancel();

    /// <summary>Stops the monitor and releases the LLM HttpClient.</summary>
    public void Dispose()
    {
        _monitorCts.Dispose();
        _llmHttp?.Dispose();
    }
}
