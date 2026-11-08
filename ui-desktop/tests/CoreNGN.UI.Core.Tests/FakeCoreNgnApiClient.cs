using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.Tests;

/// <summary>
/// In-memory test double for <see cref="ICoreNgnApiClient"/>. Test-only: never referenced by production code.
/// Stores facts/episodes/recall/branches in mutable fields and records every request for assertions.
/// </summary>
public sealed class FakeCoreNgnApiClient : ICoreNgnApiClient
{
    public Uri BaseUri { get; } = new("http://127.0.0.1:8765");

    // ------------------------------------------------------------------
    // In-memory store (fixtures populate these)
    // ------------------------------------------------------------------

    public List<MemoryFactDto> Facts { get; } = [];

    public List<MemoryEpisodeDto> Episodes { get; } = [];

    /// <summary>Canned response returned by <see cref="RecallAsync"/>.</summary>
    public OmpRecallResponse RecallResponse { get; set; } = new();

    /// <summary>Canned response returned by <see cref="GetBranchesAsync"/>.</summary>
    public BranchesResponse BranchesResponse { get; set; } = new();

    // ------------------------------------------------------------------
    // Recorded requests (for assertions)
    // ------------------------------------------------------------------

    public PinRequest? LastPinRequest { get; private set; }

    public string? LastForgetTarget { get; private set; }

    /// <summary>Every prune request in call order (dry-run first, then real).</summary>
    public List<PruneRequest> PruneRequests { get; } = [];

    public OmpRecallRequest? LastRecallRequest { get; private set; }
    public ResumeRequest? LastResumeRequest { get; private set; }

    // ------------------------------------------------------------------
    // Health & models
    // ------------------------------------------------------------------

    public Task<HealthResponse> GetHealthAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult(new HealthResponse { Status = "ok", Version = "test" });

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

        // Apply the pin/unpin to the stored fact (records are immutable → replace via `with`).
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

        // Real prune removes low-salience episodes from the in-memory store.
        if (!request.DryRun)
            Episodes.RemoveAll(e => e.QualityScore < request.MinSalienceScore);

        return Task.FromResult(new ActionResponse { Ok = true });
    }

    /// <summary>Last explain query sent (for assertions).</summary>
    public string? LastExplainQuery { get; private set; }

    /// <summary>Canned response returned by <see cref="ExplainAsync"/>.</summary>
    public ExplainResponse ExplainResponse { get; set; } = new();

    public Task<ExplainResponse> ExplainAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        LastExplainQuery = query;
        return Task.FromResult(ExplainResponse);
    }

    // ------------------------------------------------------------------
    // Branch scoping
    // ------------------------------------------------------------------

    public Task<BranchesResponse> GetBranchesAsync(string? repoIdentifier = null, CancellationToken cancellationToken = default) =>
        Task.FromResult(BranchesResponse);

    public Task<ActionResponse> MergeBranchAsync(BranchMergeRequest request, CancellationToken cancellationToken = default) =>
        Task.FromResult(new ActionResponse { Ok = true });

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------

    public Task<PipelineRunResponse> RunPipelineAsync(PipelineRunRequest request, CancellationToken cancellationToken = default) =>
        Task.FromResult(new PipelineRunResponse());

    public Task<ActionResponse> InterceptAsync(InterceptRequest request, CancellationToken cancellationToken = default) =>
        Task.FromResult(new ActionResponse { Ok = true });

    public Task<ActionResponse> ResumeAsync(ResumeRequest request, CancellationToken cancellationToken = default)
    {
        LastResumeRequest = request;
        return Task.FromResult(new ActionResponse { Ok = true });
    }

    // ------------------------------------------------------------------
    // Streams (empty in tests)
    // ------------------------------------------------------------------

    public IAsyncEnumerable<TracerEvent> TracerStream(CancellationToken cancellationToken) => EmptyAsync<TracerEvent>();

    public IAsyncEnumerable<TelemetryMetrics> TelemetryStream(CancellationToken cancellationToken) => EmptyAsync<TelemetryMetrics>();

    public IAsyncEnumerable<TracerEvent> TracerWebSocket(CancellationToken cancellationToken) => EmptyAsync<TracerEvent>();

    public Task SendCommandAsync(WsCommand command, CancellationToken cancellationToken = default) => Task.CompletedTask;

    // ------------------------------------------------------------------
    // IDisposable plumbing
    // ------------------------------------------------------------------

    ValueTask IAsyncDisposable.DisposeAsync() => ValueTask.CompletedTask;

    private static async IAsyncEnumerable<T> EmptyAsync<T>()
    {
        await Task.Yield();
        yield break;
    }
}
