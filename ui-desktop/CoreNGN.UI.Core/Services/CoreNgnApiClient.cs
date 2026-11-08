using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Threading.Channels;
using System.Runtime.CompilerServices;
using System.Text.Json;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.Services;

/// <summary>
/// Production implementation of <see cref="ICoreNgnApiClient"/> over HttpClient + ClientWebSocket.
/// SSE and WebSocket channels automatically reconnect with exponential backoff (1s → 30s cap);
/// tracer streams deduplicate replayed events by sequence number on every resubscription.
/// </summary>
public sealed class CoreNgnApiClient : ICoreNgnApiClient, IDisposable, IAsyncDisposable
{
    private const int MaxBackoffSeconds = 30;

    private readonly HttpClient _http;
    private readonly object _wsLock = new();
    private ClientWebSocket? _ws;
    private Task? _wsPumpTask;
    private Channel<TracerEvent>? _wsChannel;
    private bool _disposed;

    public CoreNgnApiClient(HttpClient http, Uri baseUri)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(baseUri);
        _http = http;
        BaseUri = baseUri;
    }

    public Uri BaseUri { get; }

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
        GetListAsync(CoreNgnJsonContext.Default.MemoryFactDto, $"/memory/facts{BuildQuery(new Dictionary<string, string?> { ["category"] = category, ["limit"] = limit.ToString() })}", cancellationToken);

    public Task<List<MemoryEpisodeDto>> GetEpisodesAsync(int limit = 20, CancellationToken cancellationToken = default) =>
        GetListAsync(CoreNgnJsonContext.Default.MemoryEpisodeDto, $"/memory/episodes?limit={limit}", cancellationToken);

    public Task<ActionResponse> PinAsync(PinRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/pin", request, CoreNgnJsonContext.Default.PinRequest, cancellationToken);

    public Task<ActionResponse> ForgetAsync(ForgetRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/forget", request, CoreNgnJsonContext.Default.ForgetRequest, cancellationToken);

    public Task<ActionResponse> PruneAsync(PruneRequest request, CancellationToken cancellationToken = default) =>
        PostAsync(CoreNgnJsonContext.Default.ActionResponse, "/memory/prune", request, CoreNgnJsonContext.Default.PruneRequest, cancellationToken);

    public async Task<ExplainResponse> ExplainAsync(string query, int topK = 8, CancellationToken cancellationToken = default)
    {
        using var response = await _http.GetAsync(new Uri(BaseUri, $"/memory/explain?query={Uri.EscapeDataString(query)}&top_k={topK}"), cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(CoreNgnJsonContext.Default.ExplainResponse, response, cancellationToken).ConfigureAwait(false))!;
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
    // Live streams (SSE + WebSocket) with automatic reconnection
    // ------------------------------------------------------------------

    /// <summary>SSE tracer channel: auto-reconnects with exponential backoff; dedupes replay by seq.</summary>
    public async IAsyncEnumerable<TracerEvent> TracerStream([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var uri = new Uri(BaseUri, "/ws/tracer/sse");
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
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                if (response is not null)
                    DisposeQuietly(response, reader);

                if (IsOperationCanceled(ex))
                    throw new OperationCanceledException("Tracer SSE stream cancelled.", ex);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false); // network drop: exponential backoff
                backoff = NextBackoff(backoff);
                continue;
            }

            // Read events until the stream ends. Yields happen outside any try/catch block.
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
                    break; // network error or clean EOF: reconnect below.

                var batch = ParseTracerBatch(message);
                if (batch is not { Count: > 0 })
                    continue; // unparseable frame or empty replay: skip.

                foreach (var evt in batch)
                {
                    if (evt.Seq <= lastSeq)
                        continue; // skip duplicates from ring-buffer replays after reconnects

                    lastSeq = evt.Seq;
                    yield return evt;
                }
            }

            DisposeQuietly(response, reader);

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false); // brief pause before resubscribe
        }
    }

    /// <summary>SSE telemetry channel: auto-reconnects with exponential backoff.</summary>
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
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                if (response is not null)
                    DisposeQuietly(response, reader);

                if (IsOperationCanceled(ex))
                    throw new OperationCanceledException("Telemetry SSE stream cancelled.", ex);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false); // network drop: exponential backoff
                backoff = NextBackoff(backoff);
                continue;
            }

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
                    break; // network error or clean EOF: reconnect below.

                var frame = JsonSerializer.Deserialize(message.Data, CoreNgnJsonContext.Default.TelemetryStreamFrame);
                if (frame is { Metrics: { } metrics } && frame.Seq > lastSeq)
                {
                    lastSeq = frame.Seq;
                    yield return metrics;
                }
            }

            DisposeQuietly(response, reader);

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false); // brief pause before resubscribe
        }
    }

    /// <summary>WebSocket tracer channel: persistent connection with exponential-backoff reconnect and periodic ping.</summary>
    public async IAsyncEnumerable<TracerEvent> TracerWebSocket([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var uri = new Uri(BaseUri, "/ws/tracer");
        long lastSeq = -1;
        var backoff = TimeSpan.FromSeconds(1);

        while (true)
        {
            Exception? connectError = null;
            try
            {
                await ConnectWebSocketAsync(uri, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (!cancellationToken.IsCancellationRequested && !_disposed)
            {
                connectError = ex;
            }

            if (connectError is not null)
            {
                if (IsOperationCanceled(connectError))
                    throw new OperationCanceledException("Tracer WebSocket stream cancelled.", connectError);
                await Task.Delay(backoff, CancellationToken.None).ConfigureAwait(false); // connection failed: exponential backoff
                backoff = NextBackoff(backoff);
                continue;
            }

            var channel = _wsChannel!; // set by ConnectWebSocketAsync under lock.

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
                    break; // channel completed or cancelled: reconnect below.

                if (!channel.Reader.TryRead(out var evt))
                    break; // channel completed between WaitToRead and read.

                if (evt.Seq > lastSeq)
                {
                    lastSeq = evt.Seq;
                    yield return evt;
                }
            }

            if (cancellationToken.IsCancellationRequested)
                yield break;
            await Task.Delay(TimeSpan.FromSeconds(1), CancellationToken.None).ConfigureAwait(false); // socket closed: brief pause before reconnect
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
        await socket!.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, cancellationToken).ConfigureAwait(false);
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
                return; // already connected (concurrent connect attempt)

            socket = new ClientWebSocket();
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
            socket.Dispose(); // ClientWebSocket is a synchronous IDisposable in .NET 8.
            throw;
        }

        // Background pump: decodes frames into TracerEvents and pushes them to the channel.
        var pumpChannel = _wsChannel!;
        _wsPumpTask = Task.Run(() => PumpFramesAsync(socket, pumpChannel), CancellationToken.None);

        // Periodic ping keeps the connection alive and detects dead peers.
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
                    return; // connection dead: consumer will reconnect.
                }

                if (result.MessageType == WebSocketMessageType.Close)
                    return;

                messageBuffer.Write(buffer, 0, result.Count);
                if (!result.EndOfMessage)
                    continue;

                var json = System.Text.Encoding.UTF8.GetString(messageBuffer.GetBuffer(), 0, (int)messageBuffer.Length);
                messageBuffer.SetLength(0);

                // Welcome frame: {"type":"welcome","replay":[...]} → push replayed events in order.
                if (json.Contains("\"welcome\"", StringComparison.Ordinal))
                {
                    var welcome = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.WelcomeFrame);
                    if (welcome?.Replay is { } replay)
                        foreach (var e in replay)
                            channel.Writer.TryWrite(e);
                    continue; // keep reading live frames after the replay.
                }

                var evt = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.TracerEvent);
                if (evt is not null)
                    channel.Writer.TryWrite(evt);
            }
        }
        finally
        {
            channel.Writer.Complete(); // signals end-of-stream to the consumer.
        }
    }

    /// <summary>Sends a periodic ping command over the shared WebSocket to keep the connection alive.</summary>
    private static async Task PingLoopAsync(ClientWebSocket socket)
    {
        var payload = JsonSerializer.SerializeToUtf8Bytes(new WsCommand { Action = "ping" }, CoreNgnJsonContext.Default.WsCommand);
        while (true)
        {
            await Task.Delay(TimeSpan.FromSeconds(25), CancellationToken.None).ConfigureAwait(false);
            try
            {
                if (socket.State != WebSocketState.Open)
                    return;
                await socket.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception)
            {
                return; // connection already dead; the receive pump will trigger reconnect.
            }
        }
    }

    private static IReadOnlyList<TracerEvent>? ParseTracerBatch(SseMessage message)
    {
        if (message.EventName == "welcome")
        {
            // Replay frame: return every replayed event in order; the caller dedupes by seq.
            var welcome = JsonSerializer.Deserialize(message.Data, CoreNgnJsonContext.Default.WelcomeFrame);
            return welcome?.Replay;
        }

        var evt = JsonSerializer.Deserialize(message.Data, CoreNgnJsonContext.Default.TracerEvent);
        return evt is null ? null : new[] { evt };
    }

    private static bool IsOperationCanceled(Exception ex) =>
        ex is OperationCanceledException || (ex.InnerException is OperationCanceledException);

    private static TimeSpan NextBackoff(TimeSpan current)
    {
        var next = TimeSpan.FromSeconds(current.TotalSeconds * 2);
        return next > TimeSpan.FromSeconds(MaxBackoffSeconds) ? TimeSpan.FromSeconds(MaxBackoffSeconds) : next;
    }

    // ------------------------------------------------------------------
    // REST helpers
    // ------------------------------------------------------------------

    private async Task<T> GetAsync<T>(System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo, string path, CancellationToken cancellationToken)
        where T : class
    {
        using var response = await _http.GetAsync(new Uri(BaseUri, path), cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(typeInfo, response, cancellationToken).ConfigureAwait(false))!;
    }

    private async Task<List<T>> GetListAsync<T>(System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> itemTypeInfo, string pathWithQuery, CancellationToken cancellationToken)
        where T : class
    {
        using var response = await _http.GetAsync(new Uri(BaseUri, pathWithQuery), cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response);
        var json = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);

        // The daemon returns a bare JSON array for list endpoints; deserialize via the context's options.
        return JsonSerializer.Deserialize<List<T>>(json, CoreNgnJsonContext.Default.Options)
            ?? throw new InvalidOperationException("Failed to deserialize list.");
    }

    private async Task<T?> ReadBodyAsAsync<T>(System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo, HttpResponseMessage response, CancellationToken cancellationToken)
        where T : class
    {
        EnsureSuccess(response);
        var json = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        return JsonSerializer.Deserialize(json, typeInfo);
    }

    private async Task<TOut> PostAsync<TIn, TOut>(System.Text.Json.Serialization.Metadata.JsonTypeInfo<TOut> outTypeInfo, string path, TIn request, System.Text.Json.Serialization.Metadata.JsonTypeInfo<TIn> inTypeInfo, CancellationToken cancellationToken)
        where TOut : class
    {
        using var content = JsonContent.Create(request, inTypeInfo);
        using var response = await _http.PostAsync(new Uri(BaseUri, path), content, cancellationToken).ConfigureAwait(false);
        return (await ReadBodyAsAsync(outTypeInfo, response, cancellationToken).ConfigureAwait(false))!;
    }

    private static void EnsureSuccess(HttpResponseMessage response)
    {
        if (!response.IsSuccessStatusCode)
            throw new HttpException((int)response.StatusCode, $"{(string?)response.RequestMessage?.Method.Method ?? "?"} {response.RequestMessage?.RequestUri?.ToString() ?? "unknown"} → HTTP {(int)response.StatusCode}");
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
            if (reader is not null)
                reader.Dispose(); // synchronous disposal; the underlying stream closes with it.
            if (response is not null)
                response.Dispose(); // HttpResponseMessage is a synchronous IDisposable in .NET 8.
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

        // Close + dispose the socket OUTSIDE the lock (await is forbidden inside a lock statement).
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
