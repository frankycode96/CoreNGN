using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>
/// Memory Vault tab: declarative facts + episodic artifacts grids with real pin / forget / prune commands.
/// Phase D: adds the Explain Breakdown panel — fetches <c>GET /memory/explain</c> for a query and exposes
/// per-candidate meters (BM25 vs vector cosine, RRF contribution, recency decay, token budget).
/// </summary>
public partial class MemoryVaultViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient _client;

    [ObservableProperty]
    private List<MemoryFactDto> _facts = [];

    [ObservableProperty]
    private List<MemoryEpisodeDto> _episodes = [];

    /// <summary>Optional category filter for the facts grid (null/empty = all).</summary>
    [ObservableProperty]
    private string? _categoryFilter;

    [ObservableProperty]
    private MemoryFactDto? _selectedFact;

    [ObservableProperty]
    private MemoryEpisodeDto? _selectedEpisode;

    /// <summary>True while a command is in flight (disables buttons).</summary>
    [ObservableProperty]
    private bool _isBusy;

    /// <summary>Last action outcome for the status line.</summary>
    [ObservableProperty]
    private string? _statusMessage = "";

    // ------------------------------------------------------------------
    // Explain Breakdown panel (Phase D)
    // ------------------------------------------------------------------

    /// <summary>Query inspected by the Explain breakdown panel.</summary>
    [ObservableProperty]
    private string? _explainQuery;

    /// <summary>Last fetched explanation report from <c>GET /memory/explain</c>.</summary>
    [ObservableProperty]
    private ExplainResponse? _explainReport;

    public IAsyncRelayCommand LoadCommand { get; }
    public IAsyncRelayCommand PinCommand { get; }
    public IAsyncRelayCommand ForgetCommand { get; }
    public IAsyncRelayCommand PruneCommand { get; }
    public IAsyncRelayCommand RunExplainCommand { get; }

    public MemoryVaultViewModel(ICoreNgnApiClient client)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        LoadCommand = new AsyncRelayCommand(() => LoadAsync(), CanExecute);
        PinCommand = new AsyncRelayCommand(() => PinSelectedFactAsync(), CanExecute);
        ForgetCommand = new AsyncRelayCommand(() => ForgetSelectedAsync(), CanExecute);
        PruneCommand = new AsyncRelayCommand(() => PruneAsync(), CanExecute);
        RunExplainCommand = new AsyncRelayCommand(RunExplainAsync, CanExecute);
    }

    private bool CanExecute() => !IsBusy;

    /// <summary>Loads facts (optionally filtered by category) and episodes from the daemon.</summary>
    public async Task LoadAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        try
        {
            Facts = await _client.GetFactsAsync(CategoryFilter, limit: 100, cancellationToken).ConfigureAwait(false);
            Episodes = await _client.GetEpisodesAsync(limit: 50, cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Loaded {Facts.Count} facts + {Episodes.Count} episodes.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            StatusMessage = $"Load failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Pins or unpins the selected declarative fact (toggle).</summary>
    public async Task PinSelectedFactAsync(CancellationToken cancellationToken = default)
    {
        if (SelectedFact is not { } fact)
        {
            StatusMessage = "Select a fact to pin.";
            return;
        }

        IsBusy = true;
        try
        {
            var request = new PinRequest
            {
                Category = fact.Category,
                Key = fact.Key,
                Pinned = !fact.Pinned, // toggle.
                GitBranch = fact.GitBranch,
            };

            await _client.PinAsync(request, cancellationToken).ConfigureAwait(false);
            StatusMessage = $"{(request.Pinned ? "Pinned" : "Unpinned")} '{fact.Key}'.";
            await LoadAsync(cancellationToken).ConfigureAwait(false); // refresh grids.
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            StatusMessage = $"Pin failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Target label armed for two-step Delete confirmation (null = disarmed).</summary>
    private string? _forgetArmedTarget;

    public string? ForgetArmedTarget
    {
        get => _forgetArmedTarget;
        private set => SetProperty(ref _forgetArmedTarget, value);
    }

    /// <summary>Forgets the selected fact or episode atomically (two-step: first Delete arms, second confirms).</summary>
    public async Task ForgetSelectedAsync(CancellationToken cancellationToken = default)
    {
        string? target = SelectedFact is { } f ? $"fact:{f.Id}" : SelectedEpisode is { } e ? $"ep:{e.Id}" : null;

        if (target is null)
        {
            StatusMessage = "Select a fact or episode to forget.";
            return;
        }

        // Two-step confirmation: the first Delete arms, only a second Delete on the same target executes.
        if (ForgetArmedTarget != target)
        {
            ForgetArmedTarget = target;
            StatusMessage = $"Press Delete again to forget '{target}'.";
            return;
        }

        ForgetArmedTarget = null; // disarm before executing (even on failure).
        IsBusy = true;
        try
        {
            await _client.ForgetAsync(new ForgetRequest { Target = target, Force = false }, cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Forgot '{target}'.";
            SelectedFact = null;
            SelectedEpisode = null;
            await LoadAsync(cancellationToken).ConfigureAwait(false); // refresh grids.
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            StatusMessage = $"Forget failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Runs a prune dry-run, then the real prune (30-day / salience 0.5 defaults).</summary>
    public async Task PruneAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        try
        {
            // Dry run first so the user sees what would be removed before committing.
            await _client.PruneAsync(new PruneRequest { OlderThanDays = 30, MinSalienceScore = 0.5, DryRun = true }, cancellationToken).ConfigureAwait(false);

            await _client.PruneAsync(new PruneRequest { OlderThanDays = 30, MinSalienceScore = 0.5, DryRun = false }, cancellationToken).ConfigureAwait(false);
            StatusMessage = "Pruned low-salience records (dry-run executed first).";
            await LoadAsync(cancellationToken).ConfigureAwait(false); // refresh grids.
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            StatusMessage = $"Prune failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Fetches the hybrid-retrieval explanation for <see cref="ExplainQuery"/> (top-8 candidates).</summary>
    public async Task RunExplainAsync(CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(ExplainQuery))
        {
            StatusMessage = "Enter a query to explain.";
            return;
        }

        IsBusy = true;
        try
        {
            ExplainReport = await _client.ExplainAsync(ExplainQuery!, topK: 8, cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Explained '{ExplainReport.Query}': {ExplainReport.Candidates.Count} candidates, " +
                $"{ExplainReport.TotalTokensUsed}/{ExplainReport.MaxTokenBudget} tokens.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            StatusMessage = $"Explain failed: {ex.Message}";
        }
        finally
        {
            IsBusy = false;
        }
    }

    // ------------------------------------------------------------------
    // Explain metric helpers (pure, unit-testable)
    // ------------------------------------------------------------------

    /// <summary>BM25 share of the combined lexical + vector signal in [0, 1] (drives the BM25 meter width).</summary>
    public static double Bm25Share(ExplainCandidate c) => Share(c.Bm25Weighted, c.VectorWeighted);

    /// <summary>Vector-cosine share of the combined lexical + vector signal in [0, 1] (drives the cosine meter width).</summary>
    public static double VectorShare(ExplainCandidate c) => Share(c.VectorWeighted, c.Bm25Weighted);

    private static double Share(double a, double b)
    {
        var total = a + b;
        return total <= 0 ? 0 : a / total;
    }

    /// <summary>Token-budget headroom: tokens left before the context ceiling (clamped to &ge; 0).</summary>
    public static int TokenHeadroom(ExplainResponse report) => Math.Max(0, report.MaxTokenBudget - report.TotalTokensUsed);
}
