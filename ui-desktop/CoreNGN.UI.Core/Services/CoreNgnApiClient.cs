using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using System.Threading.Channels;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.Services;

/// <summary>
/// Production implementation of <see cref="ICoreNgnApiClient"/> over HttpClient + ClientWebSocket.
/// SSE and WebSocket channels automatically reconnect with exponential backoff (1s → 30s cap);
/// tracer streams deduplicate replayed events by sequence number on every resubscription and
/// reset sequence tracking when the daemon restarts with a lower sequence counter.
/// </summary>
public sealed class CoreNgnApiClient : ICoreNgnApiClient, IDisposable, IAsyncDisposable
{
    public const string DefaultBaseUrl = "http://127.0.0.1:8766";
    public const int DefaultPort = 8766;
    private const int MaxBackoffSeconds = 30;

    private readonly HttpClient _http;
    private readonly string? _authToken;
    private readonly object _wsLock = new();
    private readonly SemaphoreSlim _wsSendLock = new(1, 1);
    private ClientWebSocket? _ws;
    private Task? _wsPumpTask;
    private Channel<TracerEvent>? _wsChannel;
    private long _lastSeq;
    private bool _disposed;

    public CoreNgnApiClient(HttpClient http, Uri? baseUri = null, string? authToken = null)
    {
        ArgumentNullException.ThrowIfNull(http);
        _http = http;
        BaseUri = baseUri ?? http.BaseAddress ?? ResolveDefaultBaseUri();
        _authToken = string.IsNullOrWhiteSpace(authToken)
            ? Environment.GetEnvironmentVariable("CORENGN_AUTH_TOKEN")
            : authToken;

        if (!string.IsNullOrWhiteSpace(_authToken) && _http.DefaultRequestHeaders.Authorization is null)
            _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", _authToken.Trim());
    }

    public Uri BaseUri { get; }

    /// <summary>Last observed tracer event sequence number (resets to 0 on daemon restart).</summary>
    public long LastSeq => Interlocked.Read(ref _lastSeq);

    /// <summary>
    /// Resolves the default daemon base URI from <c>CORENGN_URL</c>, <c>CORENGN_DAEMON_URL</c>,
    /// or <c>CORENGN_PORT</c> (defaulting to <c>http://127.0.0.1:8766</c>).
    /// </summary>
    public static Uri ResolveDefaultBaseUri()
    {
        var rawUrl = Environment.GetEnvironmentVariable("CORENGN_URL")
                     ?? Environment.GetEnvironmentVariable("CORENGN_DAEMON_URL");
        if (!string.IsNullOrWhiteSpace(rawUrl) && Uri.TryCreate(rawUrl.Trim(), UriKind.Absolute, out var parsedUrl))
            return parsedUrl;

        var rawPort = Environment.GetEnvironmentVariable("CORENGN_PORT");
        if (!string.IsNullOrWhiteSpace(rawPort) && int.TryParse(rawPort.Trim(), out var port) && port is > 0 and <= 65535)
            return new Uri($"http://127.0.0.1:{port}");

        return new Uri(DefaultBaseUrl);
    }

    /// <summary>
    /// Derives a <c>ws://</c> or <c>wss://</c> WebSocket URI from an <c>http://</c> or <c>https://</c> base URI via <see cref="UriBuilder"/>.
    /// </summary>
    public static Uri BuildWebSocketUri(Uri baseUri, string relativePath = "/ws/tracer")
    {
        ArgumentNullException.ThrowIfNull(baseUri);

        var target = new Uri(baseUri, string.IsNullOrWhiteSpace(relativePath) ? "/ws/tracer" : relativePath);
        var builder = new UriBuilder(target)
        {
            Scheme = string.Equals(target.Scheme, "https", StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(target.Scheme, "wss", StringComparison.OrdinalIgnoreCase)
                ? "wss"
                : "ws"
        };
        return builder.Uri;
    }

    /// <summary>
    /// Evaluates whether an incoming sequence number should be accepted, resetting <paramref name="lastSeq"/> to 0
    /// when a daemon restart produces a lower sequence number than previously observed.
    /// </summary>
    public static bool TryAdvanceSequence(long incomingSeq, ref long lastSeq, bool isReconnectFirstFrame = false) =>
        SseStreamClient.TryAdvanceSequence(incomingSeq, ref lastSeq, isReconnectFirstFrame);

    /// <summary>
    /// Parses a JSON frame envelope and checks whether its root <c>"type"</c> field is <c>"welcome"</c>.
    /// Avoids brittle substring matching (<c>json.Contains("welcome")</c>) that misclassifies regular events.
    /// </summary>
    public static bool TryParseWelcomeFrame(string json, out WelcomeFrame? welcomeFrame)
    {
        welcomeFrame = null;
        if (string.IsNullOrWhiteSpace(json))
            return false;

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return false;

            if (!root.TryGetProperty("type", out var typeProp) ||
                typeProp.ValueKind != JsonValueKind.String ||
                !string.Equals(typeProp.GetString(), "welcome", StringComparison.Ordinal))
            {
                return false;
            }

            welcomeFrame = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.WelcomeFrame);
            return welcomeFrame is not null;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool IsNonEventControlFrame(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
            return true;

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return true;

            if (root.TryGetProperty("type", out var typeProp) && typeProp.ValueKind == JsonValueKind.String)
            {
                var frameType = typeProp.GetString();
                if (frameType is "pong" or "result" or "error" && !root.TryGetProperty("event_type", out _))
                    return true;
            }

            return false;
        }
        catch (JsonException)
        {
            return true;
        }
    }

    // ------------------------------------------------------------------
    // Health & model registry
    // ------------------------------------------------------------------

    public Task<HealthResponse> GetHealthAsync(CancellationToken cancellationToken = default) =>
        GetAsync(CoreNgnJsonContext.Default.HealthResponse, "/health", cancellationToken);

    public Task<OmpModelsResponse> GetModelsAsync(CancellationToken cancellationToken = default) =>
        GetAsync(CoreNgnJsonContext.Default.OmpModelsResponse, "/models", cancellationToken);

    // ------------------------------------------------------------------
    // Recall / retain
    // ------------------------------------------------------------------

    public async Task<OmpRecallResponse> RecallAsync(OmpRecallRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        using var content = JsonContent.Create(request, CoreNgnJsonContext.Default.OmpRecallRequest);
        using var response = await _http.PostAsync(new Uri(BaseUri, "/recall"), content, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.OmpRecallResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    public async Task<OmpRetainResponse> RetainAsync(OmpRetainRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        using var content = JsonContent.Create(request, CoreNgnJsonContext.Default.OmpRetainRequest);
        using var response = await _http.PostAsync(new Uri(BaseUri, "/retain"), content, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.OmpRetainResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    // ------------------------------------------------------------------
    // Memory curation
    // ------------------------------------------------------------------

    public Task<List<MemoryFactDto>> GetFactsAsync(string? category = null, int limit = 50, CancellationToken cancellationToken = default) =>
        GetListAsync(
            CoreNgnJsonContext.Default.ListMemoryFactDto,
            $"/memory/facts{BuildQuery(new Dictionary<string, string?> { ["category"] = category, ["limit"] = limit.ToString() })}",
            cancellationToken);

    public Task<List<MemoryEpisodeDto>> GetEpisodesAsync(int limit = 20, CancellationToken cancellationToken = default) =>
        GetListAsync(
            CoreNgnJsonContext.Default.ListMemoryEpisodeDto,
            $"/memory/episodes?limit={limit}",
            cancellationToken);

    public Task<ActionResponse> PinAsync(PinRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/pin", request, CoreNgnJsonContext.Default.PinRequest, cancellationToken);

    public Task<ActionResponse> ForgetAsync(ForgetRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/forget", request, CoreNgnJsonContext.Default.ForgetRequest, cancellationToken);

    public Task<ActionResponse> PruneAsync(PruneRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/prune", request, CoreNgnJsonContext.Default.PruneRequest, cancellationToken);

    public async Task<ExplainResponse> ExplainAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        var url = new Uri(BaseUri, $"/memory/explain?query={Uri.EscapeDataString(query)}&top_k={topK}");
        using var response = await _http.GetAsync(url, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.ExplainResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    public Task<ExplainResponse> ExplainPostAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        var request = new ExplainRequest { Query = query, TopK = topK };
        return PostAsync(CoreNgnJsonContext.Default.ExplainResponse, "/memory/explain", request, CoreNgnJsonContext.Default.ExplainRequest, cancellationToken);
    }

    // ------------------------------------------------------------------
    // Git branch scoping
    // ------------------------------------------------------------------

    public async Task<BranchesResponse> GetBranchesAsync(string? repoIdentifier = null, CancellationToken cancellationToken = default)
    {
        var query = string.IsNullOrEmpty(repoIdentifier) ? "" : $"?repo_identifier={Uri.EscapeDataString(repoIdentifier)}";
        using var response = await _http.GetAsync(new Uri(BaseUri, $"/memory/branches{query}"), cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.BranchesResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    public Task<ActionResponse> MergeBranchAsync(BranchMergeRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/branch/merge", request, CoreNgnJsonContext.Default.BranchMergeRequest, cancellationToken);

    // ------------------------------------------------------------------
    // Pipeline (time-travel capable macro-FSM)
    // ------------------------------------------------------------------

    public Task<PipelineRunResponse> RunPipelineAsync(PipelineRunRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.PipelineRunResponse, "/pipeline/run", request, CoreNgnJsonContext.Default.PipelineRunRequest, cancellationToken);

    public Task<ActionResponse> InterceptAsync(InterceptRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/pipeline/intercept", request, CoreNgnJsonContext.Default.InterceptRequest, cancellationToken);

    public Task<ActionResponse> ResumeAsync(ResumeRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/pipeline/resume", request, CoreNgnJsonContext.Default.ResumeRequest, cancellationToken);

    // ------------------------------------------------------------------
    // Code Graph
    // ------------------------------------------------------------------

    public Task<List<ProjectDto>> ListProjectsAsync(CancellationToken cancellationToken = default) =>
        GetAsync(CoreNgnJsonContext.Default.ListProjectDto, "/projects", cancellationToken);

    public Task<ProjectDto> RegisterProjectAsync(RegisterProjectRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ProjectDto, "/projects", request, CoreNgnJsonContext.Default.RegisterProjectRequest, cancellationToken);

    public async Task<ProjectDto> MoveProjectAsync(string id, MoveProjectRequest request, CancellationToken cancellationToken = default)
    {
        using var content = JsonContent.Create(request, CoreNgnJsonContext.Default.MoveProjectRequest);
        using var response = await _http.PatchAsync(new Uri(BaseUri, $"/projects/{Uri.EscapeDataString(id)}/root"), content, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.ProjectDto, response, cancellationToken).ConfigureAwait(false))!;
    }

    public Task<GraphStatusResponse> GetGraphStatusAsync(CancellationToken cancellationToken = default) =>
        GetAsync(CoreNgnJsonContext.Default.GraphStatusResponse, "/graph/status", cancellationToken);

    public Task<GraphIndexResponse> IndexGraphRepoAsync(GraphIndexRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.GraphIndexResponse, "/graph/index", request, CoreNgnJsonContext.Default.GraphIndexRequest, cancellationToken);

    public Task<GraphSearchResponse> SearchGraphAsync(string? repo, string query, int limit = 30, CancellationToken cancellationToken = default)
    {
        var qs = BuildQuery(new Dictionary<string, string?>
        {
            ["repo"] = repo,
            ["q"] = query,
            ["limit"] = limit.ToString(),
        });
        return GetAsync(CoreNgnJsonContext.Default.GraphSearchResponse, $"/graph/search{qs}", cancellationToken);
    }

    public Task<GraphNeighborsResponse> GetGraphNeighborsAsync(string? repo, string node, int depth = 1, string direction = "both", int limit = 200, CancellationToken cancellationToken = default)
    {
        var qs = BuildQuery(new Dictionary<string, string?>
        {
            ["repo"] = repo,
            ["node"] = node,
            ["depth"] = depth.ToString(),
            ["direction"] = direction,
            ["limit"] = limit.ToString(),
        });
        return GetAsync(CoreNgnJsonContext.Default.GraphNeighborsResponse, $"/graph/neighbors{qs}", cancellationToken);
    }

    public Task<GraphPathResponse> FindGraphPathAsync(string? repo, string fromNode, string toNode, int maxDepth = 6, CancellationToken cancellationToken = default)
    {
        var qs = BuildQuery(new Dictionary<string, string?>
        {
            ["repo"] = repo,
            ["from"] = fromNode,
            ["to"] = toNode,
            ["max_depth"] = maxDepth.ToString(),
        });
        return GetAsync(CoreNgnJsonContext.Default.GraphPathResponse, $"/graph/path{qs}", cancellationToken);
    }

    public Task<GraphImpactResponse> GetGraphImpactAsync(string? repo, string node, int depth = 4, CancellationToken cancellationToken = default)
    {
        var qs = BuildQuery(new Dictionary<string, string?>
        {
            ["repo"] = repo,
            ["node"] = node,
            ["depth"] = depth.ToString(),
        });
        return GetAsync(CoreNgnJsonContext.Default.GraphImpactResponse, $"/graph/impact{qs}", cancellationToken);
    }

    public Task<GraphExportHtmlResponse> ExportGraphHtmlAsync(string? repo, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.GraphExportHtmlResponse, "/graph/export-html", new GraphExportHtmlRequest { Repo = repo }, CoreNgnJsonContext.Default.GraphExportHtmlRequest, cancellationToken);

    public async Task<GraphDeleteResponse> DeleteGraphRepoAsync(string repo, CancellationToken cancellationToken = default)
    {
        var qs = BuildQuery(new Dictionary<string, string?> { ["repo"] = repo });
        using var response = await _http.DeleteAsync(new Uri(BaseUri, $"/graph/repo{qs}"), cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.GraphDeleteResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    public async Task<GraphPurgeResponse> PurgeAllGraphsAsync(CancellationToken cancellationToken = default)
    {
        using var response = await _http.PostAsync(new Uri(BaseUri, "/graph/purge"), content: null, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.GraphPurgeResponse, response, cancellationToken).ConfigureAwait(false))!;
    }

    // ------------------------------------------------------------------
    // Live streams (SSE + WebSocket) with automatic reconnection
    // ------------------------------------------------------------------

    /// <summary>SSE tracer channel: auto-reconnects with exponential backoff; dedupes replay by seq and resets on daemon restart.</summary>
    public async IAsyncEnumerable<TracerEvent> TracerStream([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var uri = new Uri(BaseUri, "/ws/tracer/sse");
        long lastSeq = -1;
        Interlocked.Exchange(ref _lastSeq, 0);
        var backoff = TimeSpan.FromSeconds(1);

        while (true)
        {
            SseReader? reader = null;
            HttpResponseMessage? response = null;

            try
            {
                response = await _http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
                EnsureSuccess(response);
                reader = new SseReader(await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false));
                backoff = TimeSpan.FromSeconds(1);
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                if (response is not null)
                    DisposeQuietly(response, reader);

                if (IsOperationCanceled(ex))
                    throw new OperationCanceledException("Tracer SSE stream cancelled.", ex);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false);
                backoff = NextBackoff(backoff);
                continue;
            }

            bool isFirstFrameAfterConnect = true;

            while (true)
            {
                SseMessage? message = null;
                Exception? readError = null;
                try
                {
                    message = await reader!.ReadEventAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
                {
                    readError = ex;
                }

                if (readError is not null || message is null)
                    break;

                var batch = ParseTracerBatch(message, out var isWelcomeReplay);
                if (batch is not { Count: > 0 })
                    continue;

                if (isWelcomeReplay && lastSeq > 0 && batch[^1].Seq < lastSeq)
                {
                    // Daemon restarted with a fresh ring buffer whose highest seq is lower than our previous high-water mark.
                    lastSeq = 0;
                    Interlocked.Exchange(ref _lastSeq, 0);
                }

                foreach (var evt in batch)
                {
                    if (!TryAdvanceSequence(evt.Seq, ref lastSeq, isFirstFrameAfterConnect))
                    {
                        isFirstFrameAfterConnect = false;
                        continue;
                    }

                    isFirstFrameAfterConnect = false;
                    Interlocked.Exchange(ref _lastSeq, lastSeq);
                    yield return evt;
                }
            }

            DisposeQuietly(response, reader);

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false);
        }
    }

    /// <summary>SSE telemetry channel: auto-reconnects with exponential backoff and resets seq on reconnect/restart.</summary>
    public async IAsyncEnumerable<TelemetryMetrics> TelemetryStream([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var uri = new Uri(BaseUri, "/telemetry/stream");
        long lastSeq = -1;
        var backoff = TimeSpan.FromSeconds(1);

        while (true)
        {
            SseReader? reader = null;
            HttpResponseMessage? response = null;

            try
            {
                response = await _http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
                EnsureSuccess(response);
                reader = new SseReader(await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false));
                backoff = TimeSpan.FromSeconds(1);
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                if (response is not null)
                    DisposeQuietly(response, reader);

                if (IsOperationCanceled(ex))
                    throw new OperationCanceledException("Telemetry SSE stream cancelled.", ex);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false);
                backoff = NextBackoff(backoff);
                continue;
            }

            bool isFirstFrameAfterConnect = true;

            while (true)
            {
                SseMessage? message = null;
                Exception? readError = null;
                try
                {
                    message = await reader!.ReadEventAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
                {
                    readError = ex;
                }

                if (readError is not null || message is null)
                    break;

                if (TryParseTelemetryFrame(message.Data, out var frameSeq, out var metrics) && metrics is not null)
                {
                    if (TryAdvanceSequence(frameSeq, ref lastSeq, isFirstFrameAfterConnect))
                    {
                        isFirstFrameAfterConnect = false;
                        yield return metrics;
                    }
                    else
                    {
                        isFirstFrameAfterConnect = false;
                    }
                }
            }

            DisposeQuietly(response, reader);

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false);
        }
    }

    private static bool TryParseTelemetryFrame(string json, out long seq, out TelemetryMetrics? metrics)
    {
        seq = 0;
        metrics = null;
        if (string.IsNullOrWhiteSpace(json))
            return false;

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return false;

            if (root.TryGetProperty("metrics", out var metricsProp) && metricsProp.ValueKind == JsonValueKind.Object)
            {
                var frame = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.TelemetryStreamFrame);
                if (frame is not null)
                {
                    seq = frame.Seq;
                    metrics = frame.Metrics;
                    return true;
                }
            }

            if (root.TryGetProperty("seq", out var seqProp) && seqProp.TryGetInt64(out var parsedSeq))
                seq = parsedSeq;

            metrics = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.TelemetryMetrics);
            return metrics is not null;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>WebSocket tracer channel: persistent connection with exponential-backoff reconnect and periodic ping.</summary>
    public async IAsyncEnumerable<TracerEvent> TracerWebSocket([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var uri = BuildWebSocketUri(BaseUri, "/ws/tracer");
        long lastSeq = -1;
        Interlocked.Exchange(ref _lastSeq, 0);
        var backoff = TimeSpan.FromSeconds(1);

        while (true)
        {
            Exception? connectError = null;
            try
            {
                await ConnectWebSocketAsync(uri, cancellationToken).ConfigureAwait(false);
                backoff = TimeSpan.FromSeconds(1);
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                connectError = ex;
            }

            if (connectError is not null)
            {
                if (IsOperationCanceled(connectError))
                    throw new OperationCanceledException("Tracer WebSocket stream cancelled.", connectError);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false);
                backoff = NextBackoff(backoff);
                continue;
            }

            var channel = _wsChannel!;
            bool isFirstFrameAfterConnect = true;

            while (true)
            {
                bool hasMore;
                Exception? waitError = null;
                try
                {
                    hasMore = await channel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
                {
                    waitError = ex;
                    hasMore = false;
                }

                if (waitError is not null || !hasMore)
                    break;

                if (!channel.Reader.TryRead(out var evt))
                    break;

                if (TryAdvanceSequence(evt.Seq, ref lastSeq, isFirstFrameAfterConnect))
                {
                    isFirstFrameAfterConnect = false;
                    Interlocked.Exchange(ref _lastSeq, lastSeq);
                    yield return evt;
                }
                else
                {
                    isFirstFrameAfterConnect = false;
                }
            }

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false);
        }
    }

    public async Task SendCommandAsync(WsCommand command, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(command);

        ClientWebSocket? socket;
        lock (_wsLock)
        {
            if (_ws is null || _ws.State != WebSocketState.Open)
                throw new InvalidOperationException("Tracer WebSocket is not connected.");
            socket = _ws;
        }

        var payload = JsonSerializer.SerializeToUtf8Bytes(command, CoreNgnJsonContext.Default.WsCommand);
        await SendWebSocketFrameAsync(socket, payload, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Serializes concurrent <see cref="ClientWebSocket.SendAsync"/> operations with a <see cref="SemaphoreSlim"/>
    /// because <see cref="ClientWebSocket"/> supports only one in-flight send at a time.
    /// </summary>
    private async Task SendWebSocketFrameAsync(ClientWebSocket socket, ReadOnlyMemory<byte> payload, CancellationToken cancellationToken)
    {
        await _wsSendLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (socket.State != WebSocketState.Open)
                throw new InvalidOperationException("Tracer WebSocket is not open.");

            await socket.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _wsSendLock.Release();
        }
    }

    // ------------------------------------------------------------------
    // WebSocket internals (single shared connection + background pump)
    // ------------------------------------------------------------------

    private async Task ConnectWebSocketAsync(Uri uri, CancellationToken cancellationToken)
    {
        ClientWebSocket socket;
        lock (_wsLock)
        {
            if (_ws is { State: WebSocketState.Open })
                return;

            socket = new ClientWebSocket();
            if (!string.IsNullOrWhiteSpace(_authToken))
                socket.Options.SetRequestHeader("Authorization", $"Bearer {_authToken.Trim()}");

            _ws = socket;
            _wsChannel = Channel.CreateUnbounded<TracerEvent>();
        }

        try
        {
            await socket.ConnectAsync(uri, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            lock (_wsLock)
            {
                if (ReferenceEquals(_ws, socket))
                    _ws = null;
            }
            socket.Dispose();
            throw;
        }

        var pumpChannel = _wsChannel!;
        _wsPumpTask = Task.Run(() => PumpFramesAsync(socket, pumpChannel), CancellationToken.None);

        _ = PingLoopAsync(socket);
    }

    private static async Task PumpFramesAsync(ClientWebSocket socket, Channel<TracerEvent> channel)
    {
        var buffer = new byte[16 * 1024];
        using var messageBuffer = new MemoryStream();
        try
        {
            while (true)
            {
                WebSocketReceiveResult result;
                try
                {
                    result = await socket.ReceiveAsync(buffer, CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception)
                {
                    return;
                }

                if (result.MessageType == WebSocketMessageType.Close)
                    return;

                messageBuffer.Write(buffer, 0, result.Count);
                if (!result.EndOfMessage)
                    continue;

                var json = System.Text.Encoding.UTF8.GetString(messageBuffer.GetBuffer(), 0, (int)messageBuffer.Length);
                messageBuffer.SetLength(0);

                // Welcome frame: {"type":"welcome","replay":[...]} parsed strictly via JSON root "type" property.
                if (TryParseWelcomeFrame(json, out var welcome))
                {
                    if (welcome?.Replay is { } replay)
                    {
                        foreach (var e in replay)
                            channel.Writer.TryWrite(e);
                    }
                    continue;
                }

                if (IsNonEventControlFrame(json))
                    continue;

                var evt = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.TracerEvent);
                if (evt is not null && !string.IsNullOrEmpty(evt.EventType))
                    channel.Writer.TryWrite(evt);
            }
        }
        finally
        {
            channel.Writer.Complete();
        }
    }

    /// <summary>Sends a periodic ping command over the shared WebSocket to keep the connection alive.</summary>
    private async Task PingLoopAsync(ClientWebSocket socket)
    {
        var payload = JsonSerializer.SerializeToUtf8Bytes(new WsCommand { Action = "ping" }, CoreNgnJsonContext.Default.WsCommand);
        while (!_disposed)
        {
            await Task.Delay(TimeSpan.FromSeconds(25), CancellationToken.None).ConfigureAwait(false);
            try
            {
                if (socket.State != WebSocketState.Open)
                    return;
                await SendWebSocketFrameAsync(socket, payload, CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception)
            {
                return;
            }
        }
    }

    private static IReadOnlyList<TracerEvent>? ParseTracerBatch(SseMessage message, out bool isWelcomeReplay)
    {
        if (message.EventName == "welcome" || TryParseWelcomeFrame(message.Data, out _))
        {
            isWelcomeReplay = true;
            var welcome = JsonSerializer.Deserialize(message.Data, CoreNgnJsonContext.Default.WelcomeFrame);
            return welcome?.Replay;
        }

        isWelcomeReplay = false;
        var evt = JsonSerializer.Deserialize(message.Data, CoreNgnJsonContext.Default.TracerEvent);
        return evt is null ? null : new[] { evt };
    }

    private static bool IsOperationCanceled(Exception ex) =>
        ex is OperationCanceledException || ex.InnerException is OperationCanceledException;

    private static TimeSpan NextBackoff(TimeSpan current)
    {
        var next = TimeSpan.FromSeconds(current.TotalSeconds * 2);
        return next > TimeSpan.FromSeconds(MaxBackoffSeconds) ? TimeSpan.FromSeconds(MaxBackoffSeconds) : next;
    }

    // ------------------------------------------------------------------
    // REST helpers
    // ------------------------------------------------------------------

    private async Task<T> GetAsync<T>(JsonTypeInfo<T> typeInfo, string path, CancellationToken cancellationToken)
        where T : class
    {
        using var response = await _http.GetAsync(new Uri(BaseUri, path), cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(typeInfo, response, cancellationToken).ConfigureAwait(false))!;
    }

    private async Task<List<T>> GetListAsync<T>(JsonTypeInfo<List<T>> listTypeInfo, string pathWithQuery, CancellationToken cancellationToken)
        where T : class
    {
        using var response = await _http.GetAsync(new Uri(BaseUri, pathWithQuery), cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response);
        var json = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);

        return JsonSerializer.Deserialize(json, listTypeInfo)
            ?? throw new InvalidOperationException("Failed to deserialize list.");
    }

    private async Task<T?> ReadBodyAsAsync<T>(JsonTypeInfo<T> typeInfo, HttpResponseMessage response, CancellationToken cancellationToken)
        where T : class
    {
        EnsureSuccess(response);
        var json = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        return JsonSerializer.Deserialize(json, typeInfo);
    }

    private async Task<TOut> PostAsync<TIn, TOut>(JsonTypeInfo<TOut> outTypeInfo, string path, TIn request, JsonTypeInfo<TIn> inTypeInfo, CancellationToken cancellationToken)
        where TOut : class
    {
        using var content = JsonContent.Create(request, inTypeInfo);
        using var response = await _http.PostAsync(new Uri(BaseUri, path), content, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(outTypeInfo, response, cancellationToken).ConfigureAwait(false))!;
    }

    private static void EnsureSuccess(HttpResponseMessage response)
    {
        if (!response.IsSuccessStatusCode)
            throw new HttpException((int)response.StatusCode, $"{response.RequestMessage?.Method.Method ?? "?"} {response.RequestMessage?.RequestUri?.ToString() ?? "unknown"} → HTTP {(int)response.StatusCode}");
    }

    private static string BuildQuery(Dictionary<string, string?> parameters)
    {
        var parts = parameters
            .Where(kv => kv.Value is not null && !string.IsNullOrWhiteSpace(kv.Value))
            .Select(kv => $"{Uri.EscapeDataString(kv.Key)}={Uri.EscapeDataString(kv.Value!)}");
        return parts.Any() ? "?" + string.Join("&", parts) : "";
    }

    private static void DisposeQuietly(HttpResponseMessage? response, SseReader? reader)
    {
        try
        {
            reader?.Dispose();
            response?.Dispose();
        }
        catch (Exception)
        {
            // Best-effort cleanup on the reconnect path.
        }
    }

    public void Dispose() => DisposeCore(synchronous: true);

    public ValueTask DisposeAsync()
    {
        DisposeCore(synchronous: false);
        return ValueTask.CompletedTask;
    }

    private void DisposeCore(bool synchronous)
    {
        if (_disposed)
            return;
        _disposed = true;

        ClientWebSocket? socket;
        lock (_wsLock)
        {
            socket = _ws;
            _ws = null;
        }

        if (socket is not null)
        {
            try
            {
                if (socket.State == WebSocketState.Open && !synchronous)
                    socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "client shutdown", CancellationToken.None).GetAwaiter().GetResult();
            }
            catch (Exception)
            {
                // Best-effort close; the socket may already be dead.
            }

            try
            {
                socket.Dispose();
            }
            catch (Exception)
            {
                // Ignore disposal failures on a dead socket.
            }
        }

        if (_wsPumpTask is not null)
        {
            try
            {
                _wsPumpTask.Wait(TimeSpan.FromSeconds(2));
            }
            catch (Exception)
            {
                // Pump already terminated or still draining; nothing else to do.
            }
            _wsPumpTask = null;
        }

        if (_wsChannel is not null)
        {
            _wsChannel.Writer.Complete();
            _wsChannel = null;
        }
    }
}
