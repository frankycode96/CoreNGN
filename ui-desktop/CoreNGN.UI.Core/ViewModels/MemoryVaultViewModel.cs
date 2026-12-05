using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>
/// Memory Vault (Curation) tab: declarative facts + episodic artifacts grids with real pin / forget / prune commands.
/// Enforces two-step confirmation for both destructive <see cref="ForgetSelectedAsync"/> and <see cref="PruneAsync"/>.
/// Phase D: adds the Explain Breakdown panel — fetches <c>GET /memory/explain</c> for a query and exposes
/// per-candidate meters (BM25 vs vector cosine, RRF contribution, recency decay, token budget).
/// </summary>
public partial class MemoryVaultViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient _client;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    private ObservableCollection<MemoryFactDto> _facts = new();

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    private ObservableCollection<MemoryEpisodeDto> _episodes = new();

    /// <summary>Optional category filter for the facts grid (null/empty = all).</summary>
    [ObservableProperty]
    private string? _categoryFilter;

    [ObservableProperty]
    private MemoryFactDto? _selectedFact;

    [ObservableProperty]
    private MemoryEpisodeDto? _selectedEpisode;

    /// <summary>True while a command is in flight (disables buttons).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    [NotifyCanExecuteChangedFor(
        nameof(LoadCommand),
        nameof(PinCommand),
        nameof(ForgetCommand),
        nameof(PruneCommand),
        nameof(CancelPruneCommand),
        nameof(RunExplainCommand))]
    private bool _isBusy;

    /// <summary>Last action outcome for the status line.</summary>
    [ObservableProperty]
    private string? _statusMessage = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    /// <summary>True when neither facts nor episodes are loaded and no request is in flight.</summary>
    public bool IsEmpty => !IsBusy && Facts.Count == 0 && Episodes.Count == 0;

    /// <summary>
    /// True after a prune dry-run has executed and before the operator confirms the destructive prune.
    /// </summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(CancelPruneCommand))]
    private bool _isPruneConfirmPending;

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
    public IRelayCommand CancelPruneCommand { get; }
    public IAsyncRelayCommand RunExplainCommand { get; }
    public IRelayCommand DismissErrorCommand { get; }

    public MemoryVaultViewModel(ICoreNgnApiClient client)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        LoadCommand = new AsyncRelayCommand(() => LoadAsync(), CanExecute);
        PinCommand = new AsyncRelayCommand(() => PinSelectedFactAsync(), CanExecute);
        ForgetCommand = new AsyncRelayCommand(() => ForgetSelectedAsync(), CanExecute);
        PruneCommand = new AsyncRelayCommand(() => PruneAsync(), CanExecute);
        CancelPruneCommand = new RelayCommand(CancelPruneConfirmation, () => !IsBusy && IsPruneConfirmPending);
        RunExplainCommand = new AsyncRelayCommand(RunExplainAsync, CanExecute);
        DismissErrorCommand = new RelayCommand(() => ErrorMessage = null);
    }

    private bool CanExecute() => !IsBusy;

    /// <summary>Cancels a pending prune confirmation without executing the destructive prune.</summary>
    public void CancelPruneConfirmation()
    {
        if (!IsPruneConfirmPending)
            return;

        IsPruneConfirmPending = false;
        StatusMessage = "Prune cancelled.";
    }

    /// <summary>Loads facts (optionally filtered by category) and episodes from the daemon.</summary>
    public async Task LoadAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        ErrorMessage = null;
        try
        {
            var facts = await _client.GetFactsAsync(CategoryFilter, limit: 100, cancellationToken).ConfigureAwait(false);
            var episodes = await _client.GetEpisodesAsync(limit: 50, cancellationToken).ConfigureAwait(false);
            Facts = new ObservableCollection<MemoryFactDto>(facts);
            Episodes = new ObservableCollection<MemoryEpisodeDto>(episodes);
            StatusMessage = $"Loaded {Facts.Count} facts + {Episodes.Count} episodes.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Load failed: {ex.Message}";
            StatusMessage = ErrorMessage;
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
        ErrorMessage = null;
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
            ErrorMessage = $"Pin failed: {ex.Message}";
            StatusMessage = ErrorMessage;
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
        ErrorMessage = null;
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
            ErrorMessage = $"Forget failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>
    /// Two-step prune with <see cref="IsPruneConfirmPending"/> confirmation guard:
    /// 1st call runs <c>DryRun = true</c> and arms <see cref="IsPruneConfirmPending"/>.
    /// 2nd call (while <see cref="IsPruneConfirmPending"/> is true) executes the destructive <c>DryRun = false</c> prune and refreshes grids.
    /// </summary>
    public async Task PruneAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        ErrorMessage = null;
        try
        {
            if (!IsPruneConfirmPending)
            {
                await _client.PruneAsync(new PruneRequest { OlderThanDays = 30, MinSalienceScore = 0.5, DryRun = true }, cancellationToken).ConfigureAwait(false);
                IsPruneConfirmPending = true;
                StatusMessage = "Prune dry-run complete. Click Prune again to confirm permanent deletion.";
                return;
            }

            IsPruneConfirmPending = false;
            await _client.PruneAsync(new PruneRequest { OlderThanDays = 30, MinSalienceScore = 0.5, DryRun = false }, cancellationToken).ConfigureAwait(false);
            StatusMessage = "Pruned low-salience records (dry-run executed first).";
            await LoadAsync(cancellationToken).ConfigureAwait(false); // refresh grids.
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            IsPruneConfirmPending = false;
            ErrorMessage = $"Prune failed: {ex.Message}";
            StatusMessage = ErrorMessage;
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
        ErrorMessage = null;
        try
        {
            ExplainReport = await _client.ExplainAsync(ExplainQuery!, topK: 8, cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Explained '{ExplainReport.Query}': {ExplainReport.Candidates.Count} candidates, " +
                $"{ExplainReport.TotalTokensUsed}/{ExplainReport.MaxTokenBudget} tokens.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Explain failed: {ex.Message}";
            StatusMessage = ErrorMessage;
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

/// <summary>Alias subclass of <see cref="MemoryVaultViewModel"/> for callers referencing <c>CurationViewModel</c>.</summary>
public class CurationViewModel : MemoryVaultViewModel
{
    public CurationViewModel(ICoreNgnApiClient client)
        : base(client)
    {
    }
}
