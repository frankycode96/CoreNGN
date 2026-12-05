using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>
/// Time-Travel state inspection and branch/episode snapshot controller.
/// Fetches real branch and episodic history snapshots from <see cref="ICoreNgnApiClient"/>,
/// inspects historical artifacts and branch facts, promotes feature branches to trunk,
/// and dispatches live pipeline intercept / resume / abort commands.
/// </summary>
public partial class TimeTravelViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient _client;
    private readonly IUiDispatcher _dispatcher;

    /// <summary>Active Git branches with per-branch fact and episode counts.</summary>
    public ObservableCollection<BranchInfo> Branches { get; } = new();

    /// <summary>Historical episode snapshots fetched from the daemon.</summary>
    public ObservableCollection<MemoryEpisodeDto> Snapshots { get; } = new();

    /// <summary>Declarative facts visible in the currently selected branch/snapshot.</summary>
    public ObservableCollection<MemoryFactDto> BranchFacts { get; } = new();

    private readonly List<MemoryFactDto> _allFacts = [];
    private readonly List<MemoryEpisodeDto> _allEpisodes = [];

    [ObservableProperty]
    private BranchInfo? _selectedBranch;

    [ObservableProperty]
    private MemoryEpisodeDto? _selectedSnapshot;

    [ObservableProperty]
    private string _inspectedTask = "";

    [ObservableProperty]
    private string _inspectedArtifact = "";

    [ObservableProperty]
    private double _inspectedQualityScore;

    [ObservableProperty]
    private string _inspectedBranch = "";

    [ObservableProperty]
    private string _activeThreadId = "";

    [ObservableProperty]
    private string _targetMergeBranch = "main";

    [ObservableProperty]
    private string? _statusMessage = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEmpty))]
    [NotifyCanExecuteChangedFor(
        nameof(RefreshHistoryCommand),
        nameof(InspectSnapshotCommand),
        nameof(MergeBranchCommand),
        nameof(InterceptCommand),
        nameof(ResumeCommand),
        nameof(AbortCommand))]
    private bool _isBusy;

    /// <summary>True when no branches or episode snapshots are loaded and no request is in flight.</summary>
    public bool IsEmpty => !IsBusy && Snapshots.Count == 0 && Branches.Count == 0;

    public IAsyncRelayCommand RefreshHistoryCommand { get; }
    public IRelayCommand<MemoryEpisodeDto?> InspectSnapshotCommand { get; }
    public IAsyncRelayCommand MergeBranchCommand { get; }
    public IAsyncRelayCommand InterceptCommand { get; }
    public IAsyncRelayCommand ResumeCommand { get; }
    public IAsyncRelayCommand AbortCommand { get; }
    public IRelayCommand DismissErrorCommand { get; }

    public TimeTravelViewModel(ICoreNgnApiClient client, IUiDispatcher? dispatcher = null)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _dispatcher = dispatcher ?? ImmediateUiDispatcher.Instance;

        RefreshHistoryCommand = new AsyncRelayCommand(() => LoadSnapshotsAsync(), CanExecute);
        InspectSnapshotCommand = new RelayCommand<MemoryEpisodeDto?>(InspectSnapshot, _ => !IsBusy);
        MergeBranchCommand = new AsyncRelayCommand(() => MergeSelectedBranchAsync(), CanExecute);
        InterceptCommand = new AsyncRelayCommand(() => InterceptThreadAsync(), CanExecuteThreadAction);
        ResumeCommand = new AsyncRelayCommand(() => ResumeThreadAsync(), CanExecuteThreadAction);
        AbortCommand = new AsyncRelayCommand(() => AbortThreadAsync(), CanExecuteThreadAction);
        DismissErrorCommand = new RelayCommand(() => ErrorMessage = null);
    }

    private bool CanExecute() => !IsBusy;

    private bool CanExecuteThreadAction() => !IsBusy && !string.IsNullOrWhiteSpace(ActiveThreadId);

    partial void OnActiveThreadIdChanged(string value)
    {
        InterceptCommand.NotifyCanExecuteChanged();
        ResumeCommand.NotifyCanExecuteChanged();
        AbortCommand.NotifyCanExecuteChanged();
    }

    partial void OnSelectedBranchChanged(BranchInfo? value)
    {
        ApplyBranchFilter(value?.GitBranch);
    }

    partial void OnSelectedSnapshotChanged(MemoryEpisodeDto? value)
    {
        if (value is not null)
            InspectSnapshot(value);
    }

    /// <summary>Fetches real branch metadata, episode history snapshots, and declarative facts from the daemon.</summary>
    public async Task LoadSnapshotsAsync(CancellationToken cancellationToken = default)
    {
        IsBusy = true;
        ErrorMessage = null;
        try
        {
            var branchesTask = _client.GetBranchesAsync(cancellationToken: cancellationToken);
            var episodesTask = _client.GetEpisodesAsync(limit: 50, cancellationToken: cancellationToken);
            var factsTask = _client.GetFactsAsync(limit: 100, cancellationToken: cancellationToken);

            await Task.WhenAll(branchesTask, episodesTask, factsTask).ConfigureAwait(false);

            var branchesResponse = await branchesTask.ConfigureAwait(false);
            var episodes = await episodesTask.ConfigureAwait(false);
            var facts = await factsTask.ConfigureAwait(false);

            _dispatcher.Post(() =>
            {
                _allEpisodes.Clear();
                _allEpisodes.AddRange(episodes);

                _allFacts.Clear();
                _allFacts.AddRange(facts);

                Branches.Clear();
                foreach (var branch in branchesResponse.Branches
                             .OrderBy(b => b.IsTrunk ? 0 : 1)
                             .ThenBy(b => b.GitBranch, StringComparer.Ordinal))
                {
                    Branches.Add(branch);
                }

                var targetBranch = SelectedBranch is not null
                    ? Branches.FirstOrDefault(b => b.GitBranch == SelectedBranch.GitBranch)
                    : Branches.FirstOrDefault(b => b.Active) ?? Branches.FirstOrDefault();

                SelectedBranch = targetBranch;
                ApplyBranchFilter(targetBranch?.GitBranch);

                StatusMessage = $"Loaded {Branches.Count} branches, {Snapshots.Count} snapshots, {BranchFacts.Count} facts.";
                OnPropertyChanged(nameof(IsEmpty));
            });
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            _dispatcher.Post(() =>
            {
                ErrorMessage = $"Time-travel snapshot load failed: {ex.Message}";
                StatusMessage = ErrorMessage;
            });
        }
        finally
        {
            _dispatcher.Post(() =>
            {
                IsBusy = false;
                OnPropertyChanged(nameof(IsEmpty));
            });
        }
    }

    /// <summary>Inspects a specific historical episode snapshot and populates the state inspector fields.</summary>
    public void InspectSnapshot(MemoryEpisodeDto? snapshot)
    {
        var target = snapshot ?? SelectedSnapshot;
        if (target is null)
        {
            InspectedTask = "";
            InspectedArtifact = "";
            InspectedQualityScore = 0;
            InspectedBranch = "";
            return;
        }

        if (!ReferenceEquals(SelectedSnapshot, target))
            SelectedSnapshot = target;

        InspectedTask = target.Task;
        InspectedArtifact = target.FinalArtifact;
        InspectedQualityScore = target.QualityScore;
        InspectedBranch = target.GitBranch;
        StatusMessage = $"Inspecting snapshot ep:{target.Id} ({target.Task}) on branch '{target.GitBranch}'.";
    }

    private void ApplyBranchFilter(string? branchName)
    {
        Snapshots.Clear();
        var filteredEpisodes = string.IsNullOrWhiteSpace(branchName)
            ? _allEpisodes
            : _allEpisodes.Where(e => string.IsNullOrEmpty(e.GitBranch) || string.Equals(e.GitBranch, branchName, StringComparison.OrdinalIgnoreCase)).ToList();

        // Fallback to all episodes if none carry an explicit branch tag matching branchName
        if (filteredEpisodes.Count == 0 && _allEpisodes.Count > 0)
            filteredEpisodes = _allEpisodes;

        foreach (var ep in filteredEpisodes)
            Snapshots.Add(ep);

        BranchFacts.Clear();
        var filteredFacts = string.IsNullOrWhiteSpace(branchName)
            ? _allFacts
            : _allFacts.Where(f => string.IsNullOrEmpty(f.GitBranch) || string.Equals(f.GitBranch, branchName, StringComparison.OrdinalIgnoreCase)).ToList();

        if (filteredFacts.Count == 0 && _allFacts.Count > 0)
            filteredFacts = _allFacts;

        foreach (var fact in filteredFacts)
            BranchFacts.Add(fact);

        SelectedSnapshot = Snapshots.FirstOrDefault();
        OnPropertyChanged(nameof(IsEmpty));
    }

    /// <summary>Promotes the selected feature branch into <see cref="TargetMergeBranch"/> via <c>POST /memory/branch/merge</c>.</summary>
    public async Task MergeSelectedBranchAsync(CancellationToken cancellationToken = default)
    {
        if (SelectedBranch is null || string.IsNullOrWhiteSpace(SelectedBranch.GitBranch))
        {
            StatusMessage = "Select a source branch to merge.";
            return;
        }

        var source = SelectedBranch.GitBranch;
        var target = string.IsNullOrWhiteSpace(TargetMergeBranch) ? "main" : TargetMergeBranch.Trim();

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            var response = await _client.MergeBranchAsync(
                new BranchMergeRequest { SourceBranch = source, TargetBranch = target },
                cancellationToken).ConfigureAwait(false);

            if (!response.Ok && !string.IsNullOrWhiteSpace(response.Error))
            {
                ErrorMessage = $"Branch merge failed: {response.Error}";
                StatusMessage = ErrorMessage;
                return;
            }

            StatusMessage = $"Merged branch '{source}' into '{target}'.";
            await LoadSnapshotsAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Branch merge failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Pauses the active pipeline thread at an intercept checkpoint.</summary>
    public async Task InterceptThreadAsync(CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(ActiveThreadId))
        {
            StatusMessage = "No active pipeline thread to intercept.";
            return;
        }

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            await _client.InterceptAsync(
                new InterceptRequest { ThreadId = ActiveThreadId.Trim(), Reason = "Operator time-travel intercept" },
                cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Intercepted thread '{ActiveThreadId}'.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Intercept failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Resumes a previously intercepted pipeline thread.</summary>
    public async Task ResumeThreadAsync(CancellationToken cancellationToken = default) =>
        await SendResumeCommandAsync("resume", cancellationToken).ConfigureAwait(false);

    /// <summary>Aborts a previously intercepted pipeline thread.</summary>
    public async Task AbortThreadAsync(CancellationToken cancellationToken = default) =>
        await SendResumeCommandAsync("abort", cancellationToken).ConfigureAwait(false);

    private async Task SendResumeCommandAsync(string action, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(ActiveThreadId))
        {
            StatusMessage = $"No active thread to {action}.";
            return;
        }

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            await _client.ResumeAsync(
                new ResumeRequest { ThreadId = ActiveThreadId.Trim(), Action = action },
                cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Thread '{ActiveThreadId}' {action}d.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Time-travel {action} failed: {ex.Message}";
            StatusMessage = ErrorMessage;
        }
        finally
        {
            IsBusy = false;
        }
    }
}
