using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Core.Tests;

/// <summary>
/// In-memory test double for <see cref="ICoreNgnApiClient"/>. Test-only: never referenced by production code.
/// Stores facts/episodes/recall/branches in mutable fields and records every request for assertions.
/// </summary>
public sealed class FakeCoreNgnApiClient : ICoreNgnApiClient
{
    public Uri BaseUri { get; } = new("http://127.0.0.1:8766");

    // ------------------------------------------------------------------
    // In-memory store (fixtures populate these)
    // ------------------------------------------------------------------

    public List<MemoryFactDto> Facts { get; } = [];

    public List<MemoryEpisodeDto> Episodes { get; } = [];

    /// <summary>Canned response returned by <see cref="RecallAsync"/>.</summary>
    public OmpRecallResponse RecallResponse { get; set; } = new();

    /// <summary>Canned response returned by <see cref="GetBranchesAsync"/>.</summary>
    public BranchesResponse BranchesResponse { get; set; } = new();

    /// <summary>Canned response returned by <see cref="GetHealthAsync"/>.</summary>
    public HealthResponse HealthResponse { get; set; } = new() { Status = "ok", Version = "test", WalStatus = "WAL" };

    // ------------------------------------------------------------------
    // Recorded requests (for assertions)
    // ------------------------------------------------------------------

    public PinRequest? LastPinRequest { get; private set; }

    public string? LastForgetTarget { get; private set; }

    /// <summary>Every prune request in call order (dry-run first, then real).</summary>
    public List<PruneRequest> PruneRequests { get; } = [];

    public OmpRecallRequest? LastRecallRequest { get; private set; }
    public InterceptRequest? LastInterceptRequest { get; private set; }
    public ResumeRequest? LastResumeRequest { get; private set; }
    public BranchMergeRequest? LastMergeRequest { get; private set; }

    // ------------------------------------------------------------------
    // Health & models
    // ------------------------------------------------------------------

    public Task<HealthResponse> GetHealthAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult(HealthResponse);

    public Task<OmpModelsResponse> GetModelsAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult(new OmpModelsResponse());

    // ------------------------------------------------------------------
    // Recall / retain
    // ------------------------------------------------------------------

    public Task<OmpRecallResponse> RecallAsync(OmpRecallRequest request, CancellationToken cancellationToken = default)
    {
        LastRecallRequest = request;
        return Task.FromResult(RecallResponse);
    }

    public Task<OmpRetainResponse> RetainAsync(OmpRetainRequest request, CancellationToken cancellationToken = default) =>
        Task.FromResult(new OmpRetainResponse());

    // ------------------------------------------------------------------
    // Memory curation
    // ------------------------------------------------------------------

    public Task<List<MemoryFactDto>> GetFactsAsync(string? category = null, int limit = 50, CancellationToken cancellationToken = default)
    {
        var query = Facts.AsEnumerable();
        if (!string.IsNullOrWhiteSpace(category))
            query = query.Where(f => f.Category == category);

        return Task.FromResult(query.Take(limit).ToList());
    }

    public Task<List<MemoryEpisodeDto>> GetEpisodesAsync(int limit = 20, CancellationToken cancellationToken = default) =>
        Task.FromResult(Episodes.Take(limit).ToList());

    public Task<ActionResponse> PinAsync(PinRequest request, CancellationToken cancellationToken = default)
    {
        LastPinRequest = request;

        for (var i = 0; i < Facts.Count; i++)
            if (Facts[i].Category == request.Category && Facts[i].Key == request.Key)
            {
                Facts[i] = Facts[i] with { Pinned = request.Pinned };
                break;
            }

        return Task.FromResult(new ActionResponse { Ok = true });
    }

    public Task<ActionResponse> ForgetAsync(ForgetRequest request, CancellationToken cancellationToken = default)
    {
        LastForgetTarget = request.Target;

        if (request.Target.StartsWith("fact:", StringComparison.Ordinal))
        {
            var id = int.Parse(request.Target["fact:".Length..]);
            Facts.RemoveAll(f => f.Id == id);
        }
        else if (request.Target.StartsWith("ep:", StringComparison.Ordinal))
        {
            var id = int.Parse(request.Target["ep:".Length..]);
            Episodes.RemoveAll(e => e.Id == id);
        }

        return Task.FromResult(new ActionResponse { Ok = true });
    }

    public Task<ActionResponse> PruneAsync(PruneRequest request, CancellationToken cancellationToken = default)
    {
        PruneRequests.Add(request);

        if (!request.DryRun)
            Episodes.RemoveAll(e => e.QualityScore < request.MinSalienceScore);

        return Task.FromResult(new ActionResponse { Ok = true });
    }

    public string? LastExplainQuery { get; private set; }

    public ExplainResponse ExplainResponse { get; set; } = new();

    public Task<ExplainResponse> ExplainAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        LastExplainQuery = query;
        return Task.FromResult(ExplainResponse);
    }

    public Task<ExplainResponse> ExplainPostAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        LastExplainQuery = query;
        return Task.FromResult(ExplainResponse);
    }

    // ------------------------------------------------------------------
    // Branch scoping
    // ------------------------------------------------------------------

    public Task<BranchesResponse> GetBranchesAsync(string? repoIdentifier = null, CancellationToken cancellationToken = default) =>
        Task.FromResult(BranchesResponse);

    public Task<ActionResponse> MergeBranchAsync(BranchMergeRequest request, CancellationToken cancellationToken = default)
    {
        LastMergeRequest = request;
        return Task.FromResult(new ActionResponse { Ok = true });
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------

    public Task<PipelineRunResponse> RunPipelineAsync(PipelineRunRequest request, CancellationToken cancellationToken = default) =>
        Task.FromResult(new PipelineRunResponse());

    public Task<ActionResponse> InterceptAsync(InterceptRequest request, CancellationToken cancellationToken = default)
    {
        LastInterceptRequest = request;
        return Task.FromResult(new ActionResponse { Ok = true });
    }

    public Task<ActionResponse> ResumeAsync(ResumeRequest request, CancellationToken cancellationToken = default)
    {
        LastResumeRequest = request;
        return Task.FromResult(new ActionResponse { Ok = true });
    }

    // ------------------------------------------------------------------
    // Streams
    // ------------------------------------------------------------------

    public List<TelemetryMetrics> TelemetryFrames { get; } = [];

    public IAsyncEnumerable<TracerEvent> TracerStream(CancellationToken cancellationToken) => EmptyAsync<TracerEvent>();

    public async IAsyncEnumerable<TelemetryMetrics> TelemetryStream([System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken)
    {
        foreach (var frame in TelemetryFrames)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await Task.Yield();
            yield return frame;
        }
    }

    public IAsyncEnumerable<TracerEvent> TracerWebSocket(CancellationToken cancellationToken) => EmptyAsync<TracerEvent>();

    public Task SendCommandAsync(WsCommand command, CancellationToken cancellationToken = default) => Task.CompletedTask;

    // ------------------------------------------------------------------
    // Code Graph stubs
    // ------------------------------------------------------------------

    public GraphStatusResponse GraphStatusStub { get; set; } = new();
    public GraphSearchResponse GraphSearchStub { get; set; } = new();
    public GraphNeighborsResponse GraphNeighborsStub { get; set; } = new();
    public GraphPathResponse GraphPathStub { get; set; } = new();
    public GraphImpactResponse GraphImpactStub { get; set; } = new();
    public GraphExportHtmlResponse GraphExportHtmlStub { get; set; } = new() { Scope = "demo", Path = "/tmp/graph_demo.html", NodesCount = 2, EdgesCount = 1 };
    public GraphIndexRequest? LastGraphIndexRequest { get; private set; }

    public Task<List<ProjectDto>> ListProjectsAsync(CancellationToken cancellationToken = default) => Task.FromResult(new List<ProjectDto>());
    public Task<ProjectDto> RegisterProjectAsync(RegisterProjectRequest request, CancellationToken cancellationToken = default) => throw new NotSupportedException();
    public Task<ProjectDto> MoveProjectAsync(string id, MoveProjectRequest request, CancellationToken cancellationToken = default) => throw new NotSupportedException();

    public Task<GraphStatusResponse> GetGraphStatusAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphStatusStub);

    public Task<GraphIndexResponse> IndexGraphRepoAsync(GraphIndexRequest request, CancellationToken cancellationToken = default)
    {
        LastGraphIndexRequest = request;
        return Task.FromResult(new GraphIndexResponse
        {
            JobId = "job-test-1",
            Scope = "demo",
            RepoPath = request.RepoPath,
            Status = "queued",
        });
    }

    public Task<GraphSearchResponse> SearchGraphAsync(string? repo, string query, int limit = 30, CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphSearchStub);

    public Task<GraphNeighborsResponse> GetGraphNeighborsAsync(string? repo, string node, int depth = 1, string direction = "both", int limit = 200, CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphNeighborsStub);

    public Task<GraphPathResponse> FindGraphPathAsync(string? repo, string fromNode, string toNode, int maxDepth = 6, CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphPathStub);

    public Task<GraphImpactResponse> GetGraphImpactAsync(string? repo, string node, int depth = 4, CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphImpactStub);

    public Task<GraphExportHtmlResponse> ExportGraphHtmlAsync(string? repo, CancellationToken cancellationToken = default) =>
        Task.FromResult(GraphExportHtmlStub);

    public string? LastDeletedGraphRepo { get; private set; }
    public bool PurgeAllGraphsCalled { get; private set; }

    public Task<GraphDeleteResponse> DeleteGraphRepoAsync(string repo, CancellationToken cancellationToken = default)
    {
        LastDeletedGraphRepo = repo;
        GraphStatusStub.Repos.RemoveAll(r => r.Scope == repo || r.Root == repo);
        return Task.FromResult(new GraphDeleteResponse { Deleted = true, Scope = repo, CachePurged = true });
    }

    public Task<GraphPurgeResponse> PurgeAllGraphsAsync(CancellationToken cancellationToken = default)
    {
        PurgeAllGraphsCalled = true;
        var scopes = GraphStatusStub.Repos.Select(r => r.Scope).ToList();
        GraphStatusStub.Repos.Clear();
        return Task.FromResult(new GraphPurgeResponse { DeletedRepos = scopes.Count, Scopes = scopes, CachePurged = true });
    }

    ValueTask IAsyncDisposable.DisposeAsync() => ValueTask.CompletedTask;

    private static async IAsyncEnumerable<T> EmptyAsync<T>()
    {
        await Task.Yield();
        yield break;
    }
}
