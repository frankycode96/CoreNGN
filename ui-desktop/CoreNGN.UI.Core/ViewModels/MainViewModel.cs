using System.Windows.Input;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>The four top-level tabs of the desktop shell.</summary>
public enum MainTab
{
    Tracer,
    MemoryVault,
    RuntimeDoctor,
    Recall,
    CodeGraph,
}

/// <summary>
/// Application shell: owns all tab ViewModels, drives the daemon connection status badge,
/// the active-branch indicator and the zero-VRAM usage badge ("0 B used"), and pumps the
/// live tracer stream into <see cref="TracerCanvasViewModel"/> via <see cref="IUiDispatcher"/>.
/// </summary>
public partial class MainViewModel : ObservableObject, IDisposable
{
    private readonly ICoreNgnApiClient _client;
    private readonly IUiDispatcher _dispatcher;

    // ------------------------------------------------------------------
    // Child ViewModels (composition root hands them in via ctor injection)
    // ------------------------------------------------------------------

    public TracerCanvasViewModel Tracer { get; }
    public TimeTravelViewModel TimeTravel { get; }
    public MemoryVaultViewModel MemoryVault { get; }
    public RuntimeDoctorViewModel Doctor { get; }
    public RecallViewModel Recall { get; }
    public GraphExplorerViewModel CodeGraph { get; }

    // ------------------------------------------------------------------
    // Navigation
    // ------------------------------------------------------------------

    /// <summary>Active tab (drives the nav rail + content area).</summary>
    [ObservableProperty]
    private MainTab _selectedTab = MainTab.Tracer;

    /// <summary>Zero-based index of the active tab (for TabControl binding).</summary>
    public int SelectedTabIndex => (int)SelectedTab;

    partial void OnSelectedTabChanged(MainTab value) => OnPropertyChanged(nameof(SelectedTabIndex));

    /// <summary>Global keybinding navigation (Ctrl+1..4): parameter is the zero-based tab index as a string.</summary>
    public ICommand NavigateToCommand { get; }

    public IRelayCommand DismissErrorCommand { get; }

    private void NavigateTo(string? tabIndex)
    {
        if (int.TryParse(tabIndex, out var idx) && Enum.IsDefined(typeof(MainTab), idx))
            SelectedTab = (MainTab)idx;
    }

    // ------------------------------------------------------------------
    // Status bar badges & global error banner
    // ------------------------------------------------------------------

    /// <summary>Daemon health text for the status badge ("ok", "degraded", ... or error).</summary>
    [ObservableProperty]
    private string _daemonStatusText = "connecting…";

    /// <summary>True when the last health probe reported a healthy daemon.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ConnectionBadgeText), nameof(IsOffline))]
    private bool _isDaemonHealthy;

    /// <summary>Badge text indicating live connectivity ("CONNECTED" vs "OFFLINE").</summary>
    public string ConnectionBadgeText => IsDaemonHealthy ? "CONNECTED" : "OFFLINE";

    public bool IsOffline => !IsDaemonHealthy;

    /// <summary>The daemon's active Git branch ("" until first successful fetch).</summary>
    [ObservableProperty]
    private string _activeBranch = "";

    /// <summary>Zero-VRAM invariant badge, e.g. "0 B VRAM (CPU Pure)" from <see cref="HealthResponse.VramBytesUsed"/>.</summary>
    [ObservableProperty]
    private string _vramBadge = "0 B VRAM (CPU Pure)";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    private readonly object _lifecycleLock = new();
    private CancellationTokenSource? _cts;
    private bool _disposed;

    /// <param name="client">CoreNGN daemon client shared by all tabs.</param>
    /// <param name="llmBaseUrl">Optional local LLM base address for the Runtime Doctor ping.</param>
    /// <param name="dispatcher">UI thread dispatcher (defaults to <see cref="ImmediateUiDispatcher"/>).</param>
    public MainViewModel(ICoreNgnApiClient client, string? llmBaseUrl = null, IUiDispatcher? dispatcher = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _dispatcher = dispatcher ?? ImmediateUiDispatcher.Instance;

        Tracer = new TracerCanvasViewModel(client, _dispatcher);
        TimeTravel = Tracer.TimeTravel!;
        MemoryVault = new MemoryVaultViewModel(client);
        Doctor = new RuntimeDoctorViewModel(client, llmBaseUrl, _dispatcher);
        Recall = new RecallViewModel(client);
        CodeGraph = new GraphExplorerViewModel(client);

        NavigateToCommand = new RelayCommand<string?>(NavigateTo);
        DismissErrorCommand = new RelayCommand(() => ErrorMessage = null);
    }

    /// <summary>Starts the 5s health poll (status + VRAM badges) and the tracer SSE pump.</summary>
    public void StartMonitoring()
    {
        CancellationToken token;
        lock (_lifecycleLock)
        {
            if (_disposed)
                return;

            if (_cts is { IsCancellationRequested: false })
                return;

            _cts?.Dispose();
            _cts = new CancellationTokenSource();
            token = _cts.Token;
        }

        _ = HealthLoopAsync(token);
        _ = TracerPumpAsync(token);
    }

    /// <summary>Stops all background pumps (called on app shutdown).</summary>
    public void StopMonitoring()
    {
        CancellationTokenSource? cts;
        lock (_lifecycleLock)
        {
            cts = _cts;
            _cts = null;
        }

        if (cts is not null)
        {
            try
            {
                cts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
            finally
            {
                cts.Dispose();
            }
        }
    }

    private async Task HealthLoopAsync(CancellationToken cancellationToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromSeconds(5));
        while (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                var health = await _client.GetHealthAsync(cancellationToken).ConfigureAwait(false);
                string? activeBranch = null;

                try
                {
                    var branches = await _client.GetBranchesAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
                    activeBranch = branches.Branches.FirstOrDefault(b => b.Active)?.GitBranch ?? "";
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
                {
                    throw;
                }
                catch
                {
                    // Branch fetch is best-effort; keep the previous value on transient errors.
                }

                _dispatcher.Post(() =>
                {
                    DaemonStatusText = health.Status;
                    IsDaemonHealthy = health.Status is "ok" or "degraded";
                    VramBadge = $"{FormatBytes(health.VramBytesUsed)} VRAM (CPU Pure)";
                    ErrorMessage = null;
                    if (activeBranch is not null)
                        ActiveBranch = activeBranch;
                });
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                return;
            }
            catch (Exception ex)
            {
                _dispatcher.Post(() =>
                {
                    DaemonStatusText = $"unreachable: {ex.Message}";
                    IsDaemonHealthy = false;
                    ErrorMessage = DaemonStatusText;
                });
            }

            try
            {
                if (!await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
                    return;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                return;
            }
        }
    }

    /// <summary>Consumes the tracer SSE stream, feeding every frame into the canvas VM on the UI thread.</summary>
    private async Task TracerPumpAsync(CancellationToken cancellationToken)
    {
        try
        {
            await foreach (var evt in _client.TracerStream(cancellationToken).ConfigureAwait(false))
                _dispatcher.Post(() =>
                {
                    Tracer.ApplyEvent(evt);
                    CodeGraph.ApplyEvent(evt);
                });
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // app shutting down.
        }
    }

    /// <summary>Formats a byte count as "0 B", "1.2 KB", "3.4 MB" ...</summary>
    public static string FormatBytes(long bytes)
    {
        if (bytes <= 0)
            return "0 B";

        string[] units = ["B", "KB", "MB", "GB"];
        double value = bytes;
        int unitIndex = 0;
        while (value >= 1024 && unitIndex < units.Length - 1)
        {
            value /= 1024;
            unitIndex++;
        }

        return $"{value:0.#} {units[unitIndex]}";
    }

    /// <summary>Stops the monitor and releases resources.</summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        StopMonitoring();
        Doctor.Dispose();
    }
}
