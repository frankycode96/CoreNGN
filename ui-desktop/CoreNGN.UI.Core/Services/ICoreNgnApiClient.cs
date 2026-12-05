using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.Services;

/// <summary>
/// Strongly-typed contract over the CoreNGN Exobrain daemon REST/SSE/WebSocket surface.
/// All methods are async and cancellation-aware; streams expose <see cref="IAsyncEnumerable{T}"/> channels.
/// </summary>
public interface ICoreNgnApiClient : IAsyncDisposable
{
    /// <summary>Base address of the running daemon (e.g. http://127.0.0.1:8766).</summary>
    Uri BaseUri { get; }

    // ------------------------------------------------------------------
    // Health & model registry
    // ------------------------------------------------------------------

    Task<HealthResponse> GetHealthAsync(CancellationToken cancellationToken = default);

    Task<OmpModelsResponse> GetModelsAsync(CancellationToken cancellationToken = default);

    // ------------------------------------------------------------------
    // Hindsight recall / retain
    // ------------------------------------------------------------------

    /// <summary><c>POST /recall</c> — hybrid retrieval with the strict &lt;300 token ceiling.</summary>
    Task<OmpRecallResponse> RecallAsync(OmpRecallRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>POST /retain</c> — System-1 gated ingestion. Throws <see cref="HttpException"/> on 409 pinned-memory conflict.</summary>
    Task<OmpRetainResponse> RetainAsync(OmpRetainRequest request, CancellationToken cancellationToken = default);

    // ------------------------------------------------------------------
    // Memory curation
    // ------------------------------------------------------------------

    /// <summary><c>GET /memory/facts</c> — declarative facts, optionally filtered by category.</summary>
    Task<List<MemoryFactDto>> GetFactsAsync(string? category = null, int limit = 50, CancellationToken cancellationToken = default);

    /// <summary><c>GET /memory/episodes</c> — recent episodic artifacts with hybrid scores.</summary>
    Task<List<MemoryEpisodeDto>> GetEpisodesAsync(int limit = 20, CancellationToken cancellationToken = default);

    /// <summary><c>POST /memory/pin</c> — pin or unpin a declarative fact as immutable.</summary>
    Task<ActionResponse> PinAsync(PinRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>POST /memory/forget</c> — purge "fact:&lt;id&gt;" | "ep:&lt;id&gt;" | "&lt;n&gt;" | "category:key".</summary>
    Task<ActionResponse> ForgetAsync(ForgetRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>POST /memory/prune</c> — batch garbage-collect outdated / low-salience memories.</summary>
    Task<ActionResponse> PruneAsync(PruneRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>GET /memory/explain</c> — hybrid retrieval explanation with per-candidate score breakdowns.</summary>
    Task<ExplainResponse> ExplainAsync(string query, int topK = 8, CancellationToken cancellationToken = default);

    /// <summary><c>POST /memory/explain</c> — POST variant of hybrid retrieval explanation.</summary>
    Task<ExplainResponse> ExplainPostAsync(string query, int topK = 8, CancellationToken cancellationToken = default) =>
        ExplainAsync(query, topK, cancellationToken);

    // ------------------------------------------------------------------
    // Git branch scoping
    // ------------------------------------------------------------------

    /// <summary><c>GET /memory/branches</c> — active branches with per-branch fact/episode counts.</summary>
    Task<BranchesResponse> GetBranchesAsync(string? repoIdentifier = null, CancellationToken cancellationToken = default);

    /// <summary><c>POST /memory/branch/merge</c> — promote feature-branch memories into trunk.</summary>
    Task<ActionResponse> MergeBranchAsync(BranchMergeRequest request, CancellationToken cancellationToken = default);

    // ------------------------------------------------------------------
    // Pipeline (time-travel capable macro-FSM)
    // ------------------------------------------------------------------

    /// <summary><c>POST /pipeline/run</c> — execute one full 4-node pass with live tracer emissions.</summary>
    Task<PipelineRunResponse> RunPipelineAsync(PipelineRunRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>POST /pipeline/intercept</c> — pause an in-flight pipeline thread at its current node.</summary>
    Task<ActionResponse> InterceptAsync(InterceptRequest request, CancellationToken cancellationToken = default);

    /// <summary><c>POST /pipeline/resume</c> — resume or abort a previously intercepted thread.</summary>
    Task<ActionResponse> ResumeAsync(ResumeRequest request, CancellationToken cancellationToken = default);

    // ------------------------------------------------------------------
    // Live streams (SSE + WebSocket) with automatic reconnection
    // ------------------------------------------------------------------

    /// <summary>
    /// Live tracer event channel over the SSE variant (<c>/ws/tracer/sse</c>).
    /// Automatically reconnects with exponential backoff; on each reconnect the daemon's
    /// ring-buffer replay is re-delivered (deduplicated by sequence number, resetting when the daemon restarts).
    /// </summary>
    IAsyncEnumerable<TracerEvent> TracerStream(CancellationToken cancellationToken);

    /// <summary>
    /// Telemetry metrics channel over SSE (<c>/telemetry/stream</c>) with automatic reconnection.
    /// </summary>
    IAsyncEnumerable<TelemetryMetrics> TelemetryStream(CancellationToken cancellationToken);

    /// <summary>
    /// Live tracer event channel over the WebSocket endpoint (<c>/ws/tracer</c>).
    /// Maintains a persistent connection with exponential-backoff reconnection; sends a
    /// ping command periodically and resubscribes (replay) on every reconnect.
    /// </summary>
    IAsyncEnumerable<TracerEvent> TracerWebSocket(CancellationToken cancellationToken);

    /// <summary>Sends a client command over the tracer WebSocket (ping / intercept / resume).</summary>
    Task SendCommandAsync(WsCommand command, CancellationToken cancellationToken = default);

    // ------------------------------------------------------------------
    // Code Graph
    // ------------------------------------------------------------------

    Task<List<ProjectDto>> ListProjectsAsync(CancellationToken cancellationToken = default);
    Task<ProjectDto> RegisterProjectAsync(RegisterProjectRequest request, CancellationToken cancellationToken = default);
    Task<ProjectDto> MoveProjectAsync(string id, MoveProjectRequest request, CancellationToken cancellationToken = default);

    Task<GraphStatusResponse> GetGraphStatusAsync(CancellationToken cancellationToken = default);

    Task<GraphIndexResponse> IndexGraphRepoAsync(GraphIndexRequest request, CancellationToken cancellationToken = default);

    Task<GraphSearchResponse> SearchGraphAsync(string? repo, string query, int limit = 30, CancellationToken cancellationToken = default);

    Task<GraphNeighborsResponse> GetGraphNeighborsAsync(string? repo, string node, int depth = 1, string direction = "both", int limit = 200, CancellationToken cancellationToken = default);

    Task<GraphPathResponse> FindGraphPathAsync(string? repo, string fromNode, string toNode, int maxDepth = 6, CancellationToken cancellationToken = default);

    Task<GraphImpactResponse> GetGraphImpactAsync(string? repo, string node, int depth = 4, CancellationToken cancellationToken = default);

    Task<GraphExportHtmlResponse> ExportGraphHtmlAsync(string? repo, CancellationToken cancellationToken = default);

    Task<GraphDeleteResponse> DeleteGraphRepoAsync(string repo, CancellationToken cancellationToken = default);

    Task<GraphPurgeResponse> PurgeAllGraphsAsync(CancellationToken cancellationToken = default);
}

/// <summary>Raised when an HTTP call returns a non-2xx status.</summary>
public sealed class HttpException : Exception
{
    public HttpException(int statusCode, string message) : base($"HTTP {statusCode}: {message}") => StatusCode = statusCode;

    /// <summary>HTTP status code (e.g. 409 for pinned-memory conflict).</summary>
    public int StatusCode { get; }
}
