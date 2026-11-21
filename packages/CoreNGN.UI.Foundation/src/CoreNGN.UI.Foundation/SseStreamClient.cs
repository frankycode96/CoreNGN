using System.Globalization;
using System.Runtime.CompilerServices;

namespace CoreNGN.UI.Foundation;

/// <summary>One parsed Server-Sent Events frame: optional event name, concatenated data lines, and optional event ID.</summary>
public sealed record SseFrame(string? EventName, string Data, string? EventId = null);

/// <summary>
/// Incremental Server-Sent Events reader and reconnecting stream client.
/// Ignores <c>:comment</c> / <c>:ping</c> heartbeat lines, propagates <c>Last-Event-ID</c> and <c>since_seq</c>
/// on reconnect, resets <c>lastSeq = 0</c> when the daemon restarts with a lower sequence counter,
/// and applies bounded exponential backoff.
/// </summary>
public sealed class SseStreamClient : IDisposable, IAsyncDisposable
{
    private readonly StreamReader _reader;
    private string? _lastEventId;

    public SseStreamClient(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        _reader = new StreamReader(stream, leaveOpen: true);
    }

    /// <summary>Last non-empty <c>id:</c> field observed on the stream.</summary>
    public string? LastEventId => _lastEventId;

    /// <summary>
    /// Reads one complete SSE event frame (terminated by a blank line) while ignoring <c>:comment</c> heartbeat lines.
    /// Returns <see langword="null"/> when the stream reaches clean EOF with no pending data.
    /// </summary>
    public async Task<SseFrame?> ReadFrameAsync(CancellationToken cancellationToken = default)
    {
        string? eventName = null;
        string? eventId = null;
        var dataLines = new List<string>(2);

        while (true)
        {
            string? line = await _reader.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            if (line is null)
                return Flush();

            if (line.Length == 0)
            {
                var frame = Flush();
                if (frame is not null)
                    return frame;

                // Blank line after comment-only heartbeat (:ping): keep reading next frame.
                eventName = null;
                eventId = null;
                dataLines.Clear();
                continue;
            }

            if (IsCommentLine(line))
                continue;

            if (line.StartsWith("event:", StringComparison.Ordinal))
            {
                eventName = StripSingleLeadingSpace(line.AsSpan("event:".Length)).Trim().ToString();
            }
            else if (line.StartsWith("data:", StringComparison.Ordinal))
            {
                dataLines.Add(StripSingleLeadingSpace(line.AsSpan("data:".Length)).ToString());
            }
            else if (line.StartsWith("id:", StringComparison.Ordinal))
            {
                var parsedId = StripSingleLeadingSpace(line.AsSpan("id:".Length)).Trim().ToString();
                if (!parsedId.Contains('\0', StringComparison.Ordinal))
                {
                    eventId = parsedId;
                    _lastEventId = parsedId;
                }
            }
        }

        SseFrame? Flush() =>
            dataLines.Count == 0 ? null : new SseFrame(eventName, string.Join("\n", dataLines), eventId ?? _lastEventId);
    }

    /// <summary>Returns true when <paramref name="line"/> is an SSE comment/heartbeat line starting with <c>':'</c>.</summary>
    public static bool IsCommentLine(ReadOnlySpan<char> line) =>
        line.Length > 0 && line[0] == ':';

    /// <summary>
    /// Parses a single SSE line for line-delimited <c>data:</c> consumers, returning false for blank lines,
    /// <c>:comment</c> heartbeat lines, and non-data fields.
    /// </summary>
    public static bool TryParseDataLine(string? line, out string payload)
    {
        if (string.IsNullOrEmpty(line) || IsCommentLine(line))
        {
            payload = "";
            return false;
        }

        const string dataPrefix = "data:";
        if (!line.StartsWith(dataPrefix, StringComparison.Ordinal))
        {
            payload = "";
            return false;
        }

        var span = StripSingleLeadingSpace(line.AsSpan(dataPrefix.Length));
        payload = span.ToString();
        return payload.Length > 0;
    }

    private static ReadOnlySpan<char> StripSingleLeadingSpace(ReadOnlySpan<char> span) =>
        span.Length > 0 && span[0] == ' ' ? span[1..] : span;

    /// <summary>
    /// Evaluates whether an incoming sequence number should be accepted, resetting <paramref name="lastSeq"/> to 0
    /// when a daemon restart produces a lower sequence number than previously observed.
    /// </summary>
    public static bool TryAdvanceSequence(long incomingSeq, ref long lastSeq, bool isReconnectFirstFrame = false)
    {
        if (lastSeq >= 0 && (incomingSeq < lastSeq || (isReconnectFirstFrame && incomingSeq == 0 && lastSeq > 0)))
        {
            lastSeq = 0;
            if (incomingSeq == 0)
                return true;
        }

        if (incomingSeq <= lastSeq)
            return false;

        lastSeq = incomingSeq;
        return true;
    }

    /// <summary>Computes the next bounded exponential backoff delay (doubling up to <paramref name="maxBackoff"/>).</summary>
    public static TimeSpan NextBackoff(TimeSpan current, TimeSpan maxBackoff)
    {
        if (maxBackoff <= TimeSpan.Zero)
            return TimeSpan.Zero;

        var baseSeconds = current <= TimeSpan.Zero ? 0.5 : current.TotalSeconds;
        var next = TimeSpan.FromSeconds(baseSeconds * 2.0);
        return next > maxBackoff ? maxBackoff : next;
    }

    /// <summary>
    /// Appends <c>since_seq</c> to the request URI when <paramref name="lastSeq"/> is positive so the server can
    /// replay missed ring-buffer events.
    /// </summary>
    public static Uri BuildReconnectUri(Uri endpointUri, long lastSeq)
    {
        ArgumentNullException.ThrowIfNull(endpointUri);
        if (lastSeq <= 0)
            return endpointUri;

        var separator = string.IsNullOrEmpty(endpointUri.Query) ? "?" : "&";
        return new Uri($"{endpointUri}{separator}since_seq={lastSeq.ToString(CultureInfo.InvariantCulture)}");
    }

    /// <summary>
    /// Streams SSE frames with automatic reconnect, bounded exponential backoff, <c>Last-Event-ID</c> header,
    /// and <c>since_seq</c> query tracking.
    /// </summary>
    public static async IAsyncEnumerable<SseFrame> StreamFramesAsync(
        HttpClient http,
        Uri endpointUri,
        Func<SseFrame, long?>? sequenceSelector = null,
        TimeSpan? initialBackoff = null,
        TimeSpan? maxBackoff = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentNullException.ThrowIfNull(endpointUri);

        var minDelay = initialBackoff ?? TimeSpan.FromMilliseconds(500);
        var maxDelay = maxBackoff ?? TimeSpan.FromSeconds(15);
        var backoff = minDelay;
        long lastSeq = -1;
        string? lastEventId = null;

        while (!cancellationToken.IsCancellationRequested)
        {
            HttpResponseMessage? response = null;
            SseStreamClient? client = null;

            try
            {
                var requestUri = BuildReconnectUri(endpointUri, lastSeq);
                using var request = new HttpRequestMessage(HttpMethod.Get, requestUri);
                if (!string.IsNullOrWhiteSpace(lastEventId))
                {
                    request.Headers.TryAddWithoutValidation("Last-Event-ID", lastEventId);
                }
                else if (lastSeq > 0)
                {
                    request.Headers.TryAddWithoutValidation("Last-Event-ID", lastSeq.ToString(CultureInfo.InvariantCulture));
                }

                response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
                response.EnsureSuccessStatusCode();
                var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
                client = new SseStreamClient(stream);
                backoff = minDelay;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                DisposeQuietly(response, client);
                throw;
            }
            catch
            {
                DisposeQuietly(response, client);
                await Task.Delay(backoff, cancellationToken).ConfigureAwait(false);
                backoff = NextBackoff(backoff, maxDelay);
                continue;
            }

            bool isFirstFrameAfterConnect = true;

            while (!cancellationToken.IsCancellationRequested)
            {
                SseFrame? frame = null;
                try
                {
                    frame = await client.ReadFrameAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
                {
                    DisposeQuietly(response, client);
                    throw;
                }
                catch
                {
                    break;
                }

                if (frame is null)
                    break;

                if (!string.IsNullOrWhiteSpace(frame.EventId))
                    lastEventId = frame.EventId;

                if (sequenceSelector is not null)
                {
                    var seq = sequenceSelector(frame);
                    if (seq.HasValue && seq.Value > 0)
                    {
                        if (!TryAdvanceSequence(seq.Value, ref lastSeq, isFirstFrameAfterConnect))
                        {
                            isFirstFrameAfterConnect = false;
                            continue;
                        }
                        lastEventId = lastSeq.ToString(CultureInfo.InvariantCulture);
                    }
                }

                isFirstFrameAfterConnect = false;
                yield return frame;
            }

            DisposeQuietly(response, client);

            if (cancellationToken.IsCancellationRequested)
                yield break;

            await Task.Delay(backoff, cancellationToken).ConfigureAwait(false);
            backoff = NextBackoff(backoff, maxDelay);
        }
    }

    private static void DisposeQuietly(HttpResponseMessage? response, SseStreamClient? client)
    {
        try
        {
            client?.Dispose();
            response?.Dispose();
        }
        catch
        {
            // Ignore cleanup errors during reconnect
        }
    }

    public void Dispose() => _reader.Dispose();

    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
