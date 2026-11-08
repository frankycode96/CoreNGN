namespace CoreNGN.UI.Core.Services;

/// <summary>One parsed SSE event: optional named event + concatenated data payload.</summary>
public sealed record SseMessage(string? EventName, string Data);

/// <summary>
/// Minimal Server-Sent Events reader: consumes a <c>text/event-stream</c> body and yields
/// the JSON payload of each frame. Frames are delimited by blank lines per the SSE spec.
/// One instance wraps one response stream for its entire lifetime (the internal
/// <see cref="System.IO.StreamReader"/> buffer must not be re-instantiated or buffered bytes are lost).
/// </summary>
public sealed class SseReader : IDisposable, IAsyncDisposable
{
    private readonly System.IO.StreamReader _reader;

    /// <param name="stream">The open response body stream (e.g. from <c>HttpClient.GetStreamAsync</c>).</param>
    public SseReader(System.IO.Stream stream) =>
        _reader = new(stream, leaveOpen: true);

    /// <summary>
    /// Reads one complete SSE event (a run of field lines terminated by a blank line).
    /// Returns the parsed message, or null when the stream ends cleanly.
    /// </summary>
    public async Task<SseMessage?> ReadEventAsync(CancellationToken cancellationToken = default)
    {
        string? eventName = null;
        var dataLines = new List<string>(2);

        while (true)
        {
            string? line = await _reader.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            if (line is null)
                return Flush(); // end of stream

            if (string.IsNullOrEmpty(line))
            {
                var result = Flush();
                eventName = null;
                dataLines.Clear();
                return result;
            }

            if (line.StartsWith("event:", StringComparison.Ordinal))
            {
                eventName = line["event:".Length..].Trim();
            }
            else if (line.StartsWith("data:", StringComparison.Ordinal))
            {
                dataLines.Add(line["data:".Length..].TrimStart());
            }
            // "id:" and "retry:" fields are not needed by this client; ignore.
        }

        SseMessage? Flush() =>
            dataLines.Count == 0 ? null : new(eventName, string.Join("\n", dataLines));
    }

    public void Dispose() => _reader.Dispose(); // StreamReader exposes only synchronous disposal in .NET 8.

    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
