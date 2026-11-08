using System.Windows.Input;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>The four top-level tabs of the desktop shell.</summary>
public enum MainTab
{
    Tracer,
    MemoryVault,
    RuntimeDoctor,
    Recall,
}

/// <summary>
/// Application shell: owns all tab ViewModels, drives the daemon connection status badge,
/// the active-branch indicator and the zero-VRAM usage badge ("0 B used"), and pumps the
/// live tracer stream into <see cref="TracerCanvasViewModel"/>.
/// </summary>
public partial class MainViewModel : ObservableObject, IDisposable
{
    private readonly ICoreNgnApiClient _client;

    // ------------------------------------------------------------------
    // Child ViewModels (composition root hands them in via ctor injection)
    // ------------------------------------------------------------------

    public TracerCanvasViewModel Tracer { get; } = new();
    public MemoryVaultViewModel MemoryVault { get; }
    public RuntimeDoctorViewModel Doctor { get; }
    public RecallViewModel Recall { get; }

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

    private void NavigateTo(string? tabIndex)
    {
        if (int.TryParse(tabIndex, out var idx) && Enum.IsDefined(typeof(MainTab), idx))
            SelectedTab = (MainTab)idx;
    }

    // ------------------------------------------------------------------
    // Status bar badges
    // ------------------------------------------------------------------

    /// <summary>Daemon health text for the status badge ("ok", "degraded", ... or error).</summary>
    [ObservableProperty]
    private string _daemonStatusText = "connecting…";

    /// <summary>True when the last health probe reported a healthy daemon.</summary>
    [ObservableProperty]
    private bool _isDaemonHealthy;

    /// <summary>The daemon's active Git branch ("" until first successful fetch).</summary>
    [ObservableProperty]
    private string _activeBranch = "";

    /// <summary>Zero-VRAM invariant badge, e.g. "0 B VRAM (CPU Pure)" from <see cref="HealthResponse.VramBytesUsed"/>.</summary>
    [ObservableProperty]
    private string _vramBadge = "0 B VRAM (CPU Pure)";

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    private readonly CancellationTokenSource _cts = new();

    /// <param name="client">CoreNGN daemon client shared by all tabs.</param>
    /// <param name="llmBaseUrl">Optional local LLM base address for the Runtime Doctor ping.</param>
    public MainViewModel(ICoreNgnApiClient client, string? llmBaseUrl = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        MemoryVault = new MemoryVaultViewModel(client);
        Doctor = new RuntimeDoctorViewModel(client, llmBaseUrl);
        Recall = new RecallViewModel(client);
        NavigateToCommand = new RelayCommand<string?>(NavigateTo);
    }

    /// <summary>Starts the 5s health poll (status + VRAM badges) and the tracer SSE pump.</summary>
    public void StartMonitoring()
    {
        if (_cts.IsCancellationRequested)
            return;

        _ = HealthLoopAsync();
        _ = TracerPumpAsync();
    }

    /// <summary>Stops all background pumps (called on app shutdown).</summary>
    public void StopMonitoring() => _cts.Cancel();

    private async Task HealthLoopAsync()
    {
        while (!_cts.IsCancellationRequested)
        {
            try
            {
                var health = await _client.GetHealthAsync(_cts.Token).ConfigureAwait(false);
                DaemonStatusText = health.Status;
                IsDaemonHealthy = health.Status is "ok" or "degraded";
                VramBadge = $"{FormatBytes(health.VramBytesUsed)} VRAM (CPU Pure)";

                try
                {
                    var branches = await _client.GetBranchesAsync(cancellationToken: _cts.Token).ConfigureAwait(false);
                    ActiveBranch = branches.Branches.FirstOrDefault(b => b.Active)?.GitBranch ?? "";
                }
                catch (OperationCanceledException) when (_cts.IsCancellationRequested)
                {
                    throw; // propagate shutdown.
                }
                catch
                {
                    // Branch fetch is best-effort; keep the previous value on transient errors.
                }
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested)
            {
                return; // app shutting down.
            }
            catch (Exception ex)
            {
                DaemonStatusText = $"unreachable: {ex.Message}";
                IsDaemonHealthy = false;
            }

            try
            {
                await Task.Delay(TimeSpan.FromSeconds(5), _cts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested)
            {
                return; // app shutting down.
            }
        }
    }

    /// <summary>Consumes the tracer SSE stream, feeding every frame into the canvas VM.</summary>
    private async Task TracerPumpAsync()
    {
        try
        {
            await foreach (var evt in _client.TracerStream(_cts.Token).ConfigureAwait(false))
                DispatcherSafely(() => Tracer.ApplyEvent(evt));
        }
        catch (OperationCanceledException) when (_cts.IsCancellationRequested)
        {
            // app shutting down.
        }
    }

    /// <summary>Applies the event on the caller thread (Avalonia 11 marshals binding updates cross-thread).</summary>
    private static void DispatcherSafely(Action action) => action();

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
        _cts.Dispose();
        Doctor.Dispose();
    }
}
