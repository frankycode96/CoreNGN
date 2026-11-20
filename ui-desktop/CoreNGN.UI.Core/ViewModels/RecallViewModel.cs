using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>One selectable Git branch for the recall scope (from <c>GET /memory/branches</c>).</summary>
public sealed record BranchOption(string Name, bool IsTrunk)
{
    public override string ToString() => IsTrunk ? $"{Name} (trunk)" : Name;
}

/// <summary>
/// Recall tab: hybrid memory retrieval with branch scoping and the strict &lt;300 token ceiling.
/// Builds an <see cref="OmpRecallRequest"/> from user input, executes it against the daemon,
/// and exposes the synthesized context payload plus a live token-budget indicator.
/// </summary>
public partial class RecallViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient _client;

    // ------------------------------------------------------------------
    // Inputs
    // ------------------------------------------------------------------

    /// <summary>The recall query text.</summary>
    [ObservableProperty]
    private string _query = "";

    /// <summary>All branches returned by the daemon (trunk + feature branches).</summary>
    public ObservableCollection<BranchOption> BranchOptions { get; } = new();

    /// <summary>Currently selected branch (null = daemon default scope).</summary>
    [ObservableProperty]
    private BranchOption? _selectedBranch;

    // ------------------------------------------------------------------
    // Results
    // ------------------------------------------------------------------

    /// <summary>Observable list of recalled items for the results grid.</summary>
    public ObservableCollection<OmpRecalledItem> Items { get; } = new();

    /// <summary>Synthesized context payload ready for prompt injection.</summary>
    [ObservableProperty]
    private string _contextPayload = "";

    /// <summary>Estimated tokens of <see cref="ContextPayload"/> (strictly &lt;300).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(TokenBudgetPercent))]
    [NotifyPropertyChangedFor(nameof(IsAtCeiling))]
    private int _estimatedTokens;

    /// <summary>Token ceiling enforced by the daemon (&le;299).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(TokenBudgetPercent))]
    [NotifyPropertyChangedFor(nameof(IsAtCeiling))]
    private int _maxTokenCeiling = 299;

    /// <summary>Budget bar fill ratio in [0, 1]: estimated tokens vs. ceiling.</summary>
    public double TokenBudgetPercent =>
        MaxTokenCeiling <= 0 ? 0 : Math.Min(1.0, (double)EstimatedTokens / MaxTokenCeiling);

    /// <summary>True when the payload reached the &lt;300 token ceiling (truncation risk).</summary>
    public bool IsAtCeiling => EstimatedTokens >= MaxTokenCeiling;

    [ObservableProperty]
    private double _latencyMs;

    [ObservableProperty]
    private string? _statusMessage = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    private bool _hasSearched;

    /// <summary>True when no query is running and no recalled items are displayed.</summary>
    public bool IsEmpty => !IsBusy && Items.Count == 0;

    // ------------------------------------------------------------------
    // Commands & lifecycle
    // ------------------------------------------------------------------

    public IAsyncRelayCommand LoadBranchesCommand { get; }
    public IAsyncRelayCommand RecallCommand { get; }
    public IRelayCommand DismissErrorCommand { get; }

    /// <param name="client">CoreNGN daemon client.</param>
    public RecallViewModel(ICoreNgnApiClient client)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        LoadBranchesCommand = new AsyncRelayCommand(() => LoadBranchesAsync(), CanExecute);
        RecallCommand = new AsyncRelayCommand(RecallQueryAsync, CanExecute);
        DismissErrorCommand = new RelayCommand(() => ErrorMessage = null);
        Items.CollectionChanged += (_, _) => OnPropertyChanged(nameof(IsEmpty));
    }

    private bool CanExecute() => !IsBusy;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    [NotifyCanExecuteChangedFor(nameof(LoadBranchesCommand), nameof(RecallCommand))]
    private bool _isBusy;

    /// <summary>Loads the branch selector from <c>GET /memory/branches</c>.</summary>
    public async Task LoadBranchesAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        ErrorMessage = null;
        try
        {
            var response = await _client.GetBranchesAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
            BranchOptions.Clear();
            foreach (var branch in response.Branches.OrderBy(b => b.IsTrunk ? 0 : 1).ThenBy(b => b.GitBranch))
                BranchOptions.Add(new BranchOption(branch.GitBranch, branch.IsTrunk));

            // Pre-select the daemon's active branch when present.
            SelectedBranch = BranchOptions.FirstOrDefault(b => response.Branches.Any(x => x.Active && x.GitBranch == b.Name)) ?? BranchOptions.FirstOrDefault();
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Branch load failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Executes the recall query and refreshes results + token budget.</summary>
    public async Task RecallQueryAsync(CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(Query))
        {
            StatusMessage = "Enter a query first.";
            return;
        }

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            var request = new OmpRecallRequest
            {
                Query = Query.Trim(),
                GitBranch = SelectedBranch?.Name,
                MaxTokens = 299, // strict <300 ceiling.
            };

            var response = await _client.RecallAsync(request, cancellationToken).ConfigureAwait(false);
            Items.Clear();
            foreach (var item in response.Items)
                Items.Add(item);
            ContextPayload = response.ContextPayload;
            EstimatedTokens = response.EstimatedTokens;
            MaxTokenCeiling = response.MaxTokenCeiling > 0 ? response.MaxTokenCeiling : 299;
            LatencyMs = response.LatencyMs;
            HasSearched = true;
            StatusMessage = $"Recalled {Items.Count} items in {LatencyMs:0.##} ms ({EstimatedTokens}/{MaxTokenCeiling} tokens).";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Recall failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Builds the request that would be sent (used by tests and the UI preview).</summary>
    internal OmpRecallRequest BuildRequest() => new()
    {
        Query = Query.Trim(),
        GitBranch = SelectedBranch?.Name,
        MaxTokens = 299,
    };
}
