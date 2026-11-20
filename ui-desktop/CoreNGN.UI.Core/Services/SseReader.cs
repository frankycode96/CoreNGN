using CoreNGN.UI.Foundation;

namespace CoreNGN.UI.Core.Services;

/// <summary>One parsed SSE event: optional named event + concatenated data payload.</summary>
public sealed record SseMessage(string? EventName, string Data);

/// <summary>
/// Server-Sent Events reader backed by <see cref="SseStreamClient"/> from <c>CoreNGN.UI.Foundation</c>.
/// </summary>
public sealed class SseReader : IDisposable, IAsyncDisposable
{
    private readonly SseStreamClient _inner;

    /// <param name="stream">The open response body stream (e.g. from <c>HttpClient.GetStreamAsync</c>).</param>
    public SseReader(Stream stream) =>
        _inner = new SseStreamClient(stream);

    /// <summary>
    /// Reads one complete SSE event (a run of field lines terminated by a blank line) while ignoring comment heartbeats.
    /// Returns the parsed message, or null when the stream ends cleanly.
    /// </summary>
    public async Task<SseMessage?> ReadEventAsync(CancellationToken cancellationToken = default)
    {
        var frame = await _inner.ReadFrameAsync(cancellationToken).ConfigureAwait(false);
        return frame is null ? null : new SseMessage(frame.EventName, frame.Data);
    }

    public void Dispose() => _inner.Dispose();

    public ValueTask DisposeAsync() => _inner.DisposeAsync();
}
