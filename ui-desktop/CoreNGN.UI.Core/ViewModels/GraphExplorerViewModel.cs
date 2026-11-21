using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>6-state lifecycle FSM for the Code Graph Explorer tab.</summary>
public enum GraphLoadState
{
    Idle,
    Loading,
    Empty,
    Populated,
    Stale,
    Error,
}

/// <summary>Code Graph Explorer: index repos, search symbols, inspect uses/used-by/impact, and find A→B paths.</summary>
public partial class GraphExplorerViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient _client;

    public event Action<string>? HtmlExportReady;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(StateLabel), nameof(IsLoading), nameof(IsEmptyState))]
    private GraphLoadState _state = GraphLoadState.Idle;

    public string StateLabel => State.ToString().ToUpperInvariant();
    public bool IsLoading => State == GraphLoadState.Loading;
    public bool IsEmptyState => State == GraphLoadState.Empty;

    public ObservableCollection<GraphRepoSummaryDto> IndexedRepos { get; } = new();

    [ObservableProperty]
    private GraphRepoSummaryDto? _selectedRepo;

    [ObservableProperty]
    private string _repoPathInput = "/home/franco/Progetti/CoreNGN";

    [ObservableProperty]
    private string _searchQuery = "";

    public ObservableCollection<GraphNodeDto> SearchResults { get; } = new();

    [ObservableProperty]
    private GraphNodeDto? _selectedNode;

    public ObservableCollection<GraphNodeDto> UsesNodes { get; } = new();
    public ObservableCollection<GraphNodeDto> UsedByNodes { get; } = new();
    public ObservableCollection<GraphImpactItemDto> ImpactNodes { get; } = new();

    [ObservableProperty]
    private string _pathFromNode = "";

    [ObservableProperty]
    private string _pathToNode = "";

    public ObservableCollection<GraphEdgeDto> PathSteps { get; } = new();

    [ObservableProperty]
    private string _pathSummary = "";

    [ObservableProperty]
    private string _indexProgressText = "";

    [ObservableProperty]
    private string? _lastHtmlPath;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(DeleteButtonLabel))]
    private bool _confirmNextDelete;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PurgeButtonLabel))]
    private bool _confirmNextPurge;

    public string DeleteButtonLabel => ConfirmNextDelete ? "⚠ Confirm Delete" : "🗑 Delete Graph";
    public string PurgeButtonLabel => ConfirmNextPurge ? "⚠ Confirm Purge All" : "🧹 Purge All";

    [ObservableProperty]
    private string _statusMessage = "Select a folder under ~/Progetti and click Index Repo.";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    public IAsyncRelayCommand LoadStatusCommand { get; }
    public IAsyncRelayCommand IndexRepoCommand { get; }
    public IAsyncRelayCommand SearchCommand { get; }
    public IAsyncRelayCommand LoadNodeDetailsCommand { get; }
    public IAsyncRelayCommand FindPathCommand { get; }
    public IAsyncRelayCommand OpenInteractiveGraphCommand { get; }
    public IAsyncRelayCommand DeleteRepoCommand { get; }
    public IAsyncRelayCommand PurgeAllCommand { get; }
    public IRelayCommand DismissErrorCommand { get; }

    public GraphExplorerViewModel(ICoreNgnApiClient client)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));

        LoadStatusCommand = new AsyncRelayCommand(LoadStatusAsync);
        IndexRepoCommand = new AsyncRelayCommand(IndexRepoAsync);
        SearchCommand = new AsyncRelayCommand(SearchAsync);
        LoadNodeDetailsCommand = new AsyncRelayCommand(LoadNodeDetailsAsync);
        FindPathCommand = new AsyncRelayCommand(FindPathAsync);
        OpenInteractiveGraphCommand = new AsyncRelayCommand(OpenInteractiveGraphAsync);
        DeleteRepoCommand = new AsyncRelayCommand(DeleteRepoAsync);
        PurgeAllCommand = new AsyncRelayCommand(PurgeAllAsync);
        DismissErrorCommand = new RelayCommand(() =>
        {
            ErrorMessage = null;
            if (State == GraphLoadState.Error)
                State = IndexedRepos.Count > 0 ? GraphLoadState.Populated : GraphLoadState.Idle;
        });
    }

    partial void OnSelectedNodeChanged(GraphNodeDto? value)
    {
        if (value is not null)
        {
            if (string.IsNullOrWhiteSpace(PathFromNode))
                PathFromNode = value.Label;
            _ = LoadNodeDetailsAsync();
        }
    }

    partial void OnSelectedRepoChanged(GraphRepoSummaryDto? value)
    {
        ConfirmNextDelete = false;
        ConfirmNextPurge = false;
        if (value is not null && !string.IsNullOrWhiteSpace(value.Root))
            RepoPathInput = value.Root;
    }

    public void SetSelectedFolderPath(string folderPath)
    {
        if (!string.IsNullOrWhiteSpace(folderPath))
        {
            RepoPathInput = folderPath.Trim();
            StatusMessage = $"Selected folder: {RepoPathInput}";
        }
    }

    public async Task LoadStatusAsync(CancellationToken cancellationToken = default)
    {
        State = GraphLoadState.Loading;
        ErrorMessage = null;
        try
        {
            var prevScope = SelectedRepo?.Scope;
            var status = await _client.GetGraphStatusAsync(cancellationToken).ConfigureAwait(false);
            IndexedRepos.Clear();
            foreach (var r in status.Repos)
                IndexedRepos.Add(r);

            SelectedRepo = (prevScope is not null ? IndexedRepos.FirstOrDefault(r => r.Scope == prevScope) : null)
                ?? IndexedRepos.FirstOrDefault();

            if (IndexedRepos.Count == 0)
            {
                State = GraphLoadState.Empty;
                StatusMessage = "No indexed repositories yet.";
            }
            else
            {
                State = GraphLoadState.Populated;
                StatusMessage = $"Indexed {IndexedRepos.Count} repo(s).";
            }
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Failed loading code graph status: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    public async Task IndexRepoAsync(CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(RepoPathInput))
        {
            ErrorMessage = "Enter a repository path inside ~/Progetti.";
            State = GraphLoadState.Error;
            return;
        }

        State = GraphLoadState.Loading;
        ErrorMessage = null;
        IndexProgressText = "Scheduling background index…";
        try
        {
            var resp = await _client.IndexGraphRepoAsync(
                new GraphIndexRequest { RepoPath = RepoPathInput.Trim(), Force = false },
                cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Index queued ({resp.JobId}) for scope {resp.Scope}.";
            IndexProgressText = StatusMessage;
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Index failed: {ex.Message}";
            IndexProgressText = "";
            State = GraphLoadState.Error;
        }
    }

    public async Task SearchAsync(CancellationToken cancellationToken = default)
    {
        State = GraphLoadState.Loading;
        ErrorMessage = null;
        try
        {
            var repoArg = SelectedRepo?.Scope ?? (string.IsNullOrWhiteSpace(RepoPathInput) ? null : RepoPathInput.Trim());
            var resp = await _client.SearchGraphAsync(repoArg, SearchQuery.Trim(), 40, cancellationToken).ConfigureAwait(false);
            SearchResults.Clear();
            foreach (var node in resp.Nodes)
                SearchResults.Add(node);

            SelectedNode = SearchResults.FirstOrDefault();
            State = SearchResults.Count > 0 ? GraphLoadState.Populated : GraphLoadState.Empty;
            StatusMessage = $"Found {SearchResults.Count} symbol(s) in {resp.Scope}.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Graph search failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    public async Task LoadNodeDetailsAsync(CancellationToken cancellationToken = default)
    {
        var node = SelectedNode;
        if (node is null)
            return;

        ErrorMessage = null;
        try
        {
            var repoArg = SelectedRepo?.Scope ?? (string.IsNullOrWhiteSpace(RepoPathInput) ? null : RepoPathInput.Trim());
            var outTask = _client.GetGraphNeighborsAsync(repoArg, node.NodeId, depth: 1, direction: "out", limit: 100, cancellationToken: cancellationToken);
            var inTask = _client.GetGraphNeighborsAsync(repoArg, node.NodeId, depth: 1, direction: "in", limit: 100, cancellationToken: cancellationToken);
            var impTask = _client.GetGraphImpactAsync(repoArg, node.NodeId, depth: 3, cancellationToken: cancellationToken);
            await Task.WhenAll(outTask, inTask, impTask).ConfigureAwait(false);

            UsesNodes.Clear();
            foreach (var n in outTask.Result.Nodes)
                UsesNodes.Add(n);

            UsedByNodes.Clear();
            foreach (var n in inTask.Result.Nodes)
                UsedByNodes.Add(n);

            ImpactNodes.Clear();
            foreach (var item in impTask.Result.Items)
                ImpactNodes.Add(item);

            StatusMessage = $"Inspecting '{node.Label}': uses {UsesNodes.Count}, used-by {UsedByNodes.Count}, impact {ImpactNodes.Count}.";
            State = GraphLoadState.Populated;
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Node inspection failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    public async Task FindPathAsync(CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(PathFromNode) || string.IsNullOrWhiteSpace(PathToNode))
        {
            PathSummary = "Provide both 'From' and 'To' symbols.";
            return;
        }

        State = GraphLoadState.Loading;
        ErrorMessage = null;
        try
        {
            var repoArg = SelectedRepo?.Scope ?? (string.IsNullOrWhiteSpace(RepoPathInput) ? null : RepoPathInput.Trim());
            var resp = await _client.FindGraphPathAsync(repoArg, PathFromNode.Trim(), PathToNode.Trim(), maxDepth: 6, cancellationToken: cancellationToken).ConfigureAwait(false);
            PathSteps.Clear();
            foreach (var edge in resp.Edges)
                PathSteps.Add(edge);

            PathSummary = resp.Found
                ? $"Shortest path depth = {resp.Depth} ({resp.Edges.Count} edge(s))."
                : $"No path found within depth 6 between '{PathFromNode}' and '{PathToNode}'.";
            State = GraphLoadState.Populated;
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Path search failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    public async Task OpenInteractiveGraphAsync(CancellationToken cancellationToken = default)
    {
        ErrorMessage = null;
        try
        {
            var repoArg = SelectedRepo?.Scope ?? (string.IsNullOrWhiteSpace(RepoPathInput) ? null : RepoPathInput.Trim());
            var resp = await _client.ExportGraphHtmlAsync(repoArg, cancellationToken).ConfigureAwait(false);
            LastHtmlPath = resp.Path;
            StatusMessage = $"Exported interactive HTML ({resp.NodesCount} nodes) to {resp.Path}";
            HtmlExportReady?.Invoke(resp.Path);
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"HTML export failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    private void ClearDisplayedGraphData()
    {
        SearchResults.Clear();
        SelectedNode = null;
        UsesNodes.Clear();
        UsedByNodes.Clear();
        ImpactNodes.Clear();
        PathSteps.Clear();
        PathSummary = "";
        LastHtmlPath = null;
    }

    public async Task DeleteRepoAsync(CancellationToken cancellationToken = default)
    {
        var target = SelectedRepo?.Scope ?? (string.IsNullOrWhiteSpace(RepoPathInput) ? null : RepoPathInput.Trim());
        if (string.IsNullOrWhiteSpace(target))
        {
            ErrorMessage = "Select a repository graph to delete.";
            return;
        }

        if (!ConfirmNextDelete)
        {
            ConfirmNextDelete = true;
            ConfirmNextPurge = false;
            StatusMessage = $"Click 'Confirm Delete' again to remove graph & cache for '{SelectedRepo?.DisplayName ?? target}'.";
            return;
        }

        ConfirmNextDelete = false;
        State = GraphLoadState.Loading;
        ErrorMessage = null;
        try
        {
            var resp = await _client.DeleteGraphRepoAsync(target, cancellationToken).ConfigureAwait(false);
            ClearDisplayedGraphData();
            await LoadStatusAsync(cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Deleted graph '{resp.Scope}' (cache purged={resp.CachePurged}).";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Delete failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    public async Task PurgeAllAsync(CancellationToken cancellationToken = default)
    {
        if (!ConfirmNextPurge)
        {
            ConfirmNextPurge = true;
            ConfirmNextDelete = false;
            StatusMessage = "Click 'Confirm Purge All' again to erase ALL code graphs, disk caches, and HTML exports.";
            return;
        }

        ConfirmNextPurge = false;
        State = GraphLoadState.Loading;
        ErrorMessage = null;
        try
        {
            var resp = await _client.PurgeAllGraphsAsync(cancellationToken).ConfigureAwait(false);
            ClearDisplayedGraphData();
            await LoadStatusAsync(cancellationToken).ConfigureAwait(false);
            StatusMessage = $"Purged {resp.DeletedRepos} graph(s) and disk cache.";
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Purge failed: {ex.Message}";
            State = GraphLoadState.Error;
        }
    }

    /// <summary>Consume live <c>graph_index</c> tracer frames for real-time UI feedback.</summary>
    public void ApplyEvent(TracerEvent evt)
    {
        if (!string.Equals(evt.EventType, "graph_index", StringComparison.Ordinal))
            return;

        var stage = evt.Payload?["stage"]?.ToString() ?? evt.Status;
        if (string.Equals(stage, "started", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(evt.Status, "running", StringComparison.OrdinalIgnoreCase))
        {
            State = GraphLoadState.Loading;
            IndexProgressText = "Indexing repository with Graphify AST parser…";
        }
        else if (string.Equals(stage, "completed", StringComparison.OrdinalIgnoreCase) ||
                 string.Equals(evt.Status, "ok", StringComparison.OrdinalIgnoreCase))
        {
            var changed = evt.Payload?["changed"]?.ToString() ?? "?";
            var nodes = evt.Payload?["nodes_count"]?.ToString() ?? "?";
            var edges = evt.Payload?["edges_count"]?.ToString() ?? "?";
            IndexProgressText = $"Index complete: changed={changed}, nodes={nodes}, edges={edges}";
            StatusMessage = IndexProgressText;
            State = GraphLoadState.Stale;
        }
        else if (string.Equals(evt.Status, "error", StringComparison.OrdinalIgnoreCase))
        {
            IndexProgressText = "Indexing failed.";
            ErrorMessage = "Code graph indexing reported an error.";
            State = GraphLoadState.Error;
        }
    }
}
