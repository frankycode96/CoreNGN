using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace CoreNGN.UI.Foundation.Tests;

public sealed record SamplePingRequest([property: JsonPropertyName("message")] string Message);
public sealed record SamplePingResponse([property: JsonPropertyName("status")] string Status, [property: JsonPropertyName("echo")] string Echo);

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(SamplePingRequest))]
[JsonSerializable(typeof(SamplePingResponse))]
internal partial class FoundationTestJsonContext : JsonSerializerContext
{
}

public class FoundationTests
{
    private sealed class RecordingHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _responder;

        public HttpRequestMessage? LastRequest { get; private set; }
        public string? LastContentType { get; private set; }
        public string? LastAuthHeader { get; private set; }
        public string? LastBody { get; private set; }
        public List<Uri> RequestedUris { get; } = [];
        public List<string?> LastEventIds { get; } = [];

        public RecordingHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> responder) =>
            _responder = responder;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            LastRequest = request;
            if (request.RequestUri is not null)
                RequestedUris.Add(request.RequestUri);
            LastAuthHeader = request.Headers.Authorization?.ToString();
            LastEventIds.Add(request.Headers.TryGetValues("Last-Event-ID", out var values) ? values.FirstOrDefault() : null);
            LastContentType = request.Content?.Headers.ContentType?.MediaType;
            if (request.Content is not null)
                LastBody = await request.Content.ReadAsStringAsync(cancellationToken);

            return await _responder(request, cancellationToken);
        }
    }

    private sealed class TestDaemonClient : DaemonHttpClientBase
    {
        public TestDaemonClient(Uri baseUri, HttpClient http, string? authToken = null)
            : base(baseUri, http, authToken)
        {
        }

        public Task<SamplePingResponse> GetStatusAsync(CancellationToken ct = default) =>
            SendGetAsync("/api/status", FoundationTestJsonContext.Default.SamplePingResponse, ct);

        public Task<SamplePingResponse> PostPingAsync(SamplePingRequest req, CancellationToken ct = default) =>
            SendPostJsonAsync("/api/ping", req, FoundationTestJsonContext.Default.SamplePingRequest, FoundationTestJsonContext.Default.SamplePingResponse, ct);

        public Task<SamplePingResponse> UploadAsync(Stream file, string fileName, CancellationToken ct = default) =>
            SendMultipartFileAsync("/api/upload", file, fileName, "application/pdf", FoundationTestJsonContext.Default.SamplePingResponse, ct: ct);
    }

    [Fact]
    public async Task ImmediateUiDispatcher_ExecutesPostAndInvokeAsyncSynchronously()
    {
        var dispatcher = ImmediateUiDispatcher.Instance;
        int counter = 0;

        dispatcher.Post(() => counter += 5);
        Assert.Equal(5, counter);

        await dispatcher.InvokeAsync(async () =>
        {
            await Task.Yield();
            counter += 10;
        });
        Assert.Equal(15, counter);

        Assert.Throws<ArgumentNullException>(() => dispatcher.Post(null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => dispatcher.InvokeAsync(null!));
    }

    [Fact]
    public void DaemonProcessManager_DiscoversRepositoryRoot_AndBuildsArgumentListWithoutStringInterpolation()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "corengn_foundation_test_" + Guid.NewGuid().ToString("N"));
        var subDir = Path.Combine(tempRoot, "ui", "bin", "Release");
        var markerDir = Path.Combine(tempRoot, "ascore", "src");
        var venvBin = Path.Combine(tempRoot, ".venv", "bin");
        Directory.CreateDirectory(subDir);
        Directory.CreateDirectory(markerDir);
        Directory.CreateDirectory(venvBin);
        File.WriteAllText(Path.Combine(tempRoot, "pyproject.toml"), "[project]\nname = \"test\"\n");
        var fakePython = Path.Combine(venvBin, "python");
        File.WriteAllText(fakePython, "");

        try
        {
            var options = new DaemonLaunchOptions
            {
                ServiceDisplayName = "ASCore",
                PythonModule = "ascore.cli",
                DefaultPort = 8775,
                MarkerFiles = ["pyproject.toml"],
                MarkerDirectories = ["ascore"],
                PythonPathRelativeDirs = [Path.Combine("ascore", "src")]
            };

            var manager = new DaemonProcessManager(options);
            var discoveredRoot = manager.FindRepositoryRoot(baseDirectoryOverride: subDir, currentDirectoryOverride: subDir);
            Assert.Equal(Path.GetFullPath(tempRoot), discoveredRoot);

            var pythonExe = manager.FindPythonExecutable(discoveredRoot);
            Assert.Equal(fakePython, pythonExe);

            var startInfo = manager.BuildProcessStartInfo(fakePython, discoveredRoot!, new Uri("http://127.0.0.1:8775"));
            Assert.Equal(fakePython, startInfo.FileName);
            Assert.True(startInfo.RedirectStandardOutput);
            Assert.True(startInfo.RedirectStandardError);
            Assert.False(startInfo.UseShellExecute);
            Assert.Equal(["-m", "ascore.cli", "serve", "--host", "127.0.0.1", "--port", "8775"], startInfo.ArgumentList);
            Assert.Contains(markerDir, startInfo.Environment["PYTHONPATH"]);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public async Task SseStreamClient_IgnoresCommentHeartbeats_AndParsesEventsAndIds()
    {
        const string sseStreamText =
            ":ping heartbeat 1\n\n" +
            ": comment line\n" +
            "id: 42\n" +
            "event: ingest_progress\n" +
            "data: {\"seq\":42,\"stage\":\"Fetch\"}\n\n" +
            ":ping heartbeat 2\n" +
            "id: 43\n" +
            "data: line1\n" +
            "data: line2\n\n";

        using var ms = new MemoryStream(Encoding.UTF8.GetBytes(sseStreamText));
        await using var client = new SseStreamClient(ms);

        var frame1 = await client.ReadFrameAsync();
        Assert.NotNull(frame1);
        Assert.Equal("ingest_progress", frame1!.EventName);
        Assert.Equal("42", frame1.EventId);
        Assert.Equal("{\"seq\":42,\"stage\":\"Fetch\"}", frame1.Data);

        var frame2 = await client.ReadFrameAsync();
        Assert.NotNull(frame2);
        Assert.Null(frame2!.EventName);
        Assert.Equal("43", frame2.EventId);
        Assert.Equal("line1\nline2", frame2.Data);

        var eof = await client.ReadFrameAsync();
        Assert.Null(eof);
    }

    [Fact]
    public void SseStreamClient_TryAdvanceSequence_ResetsWhenDaemonRestartsWithLowerSequence()
    {
        long lastSeq = -1;

        Assert.True(SseStreamClient.TryAdvanceSequence(5, ref lastSeq));
        Assert.Equal(5, lastSeq);

        Assert.False(SseStreamClient.TryAdvanceSequence(5, ref lastSeq));
        Assert.Equal(5, lastSeq);

        // Daemon restarts and emits sequence 1 (< 5): resets lastSeq and accepts frame 1
        Assert.True(SseStreamClient.TryAdvanceSequence(1, ref lastSeq));
        Assert.Equal(1, lastSeq);

        Assert.True(SseStreamClient.TryAdvanceSequence(2, ref lastSeq));
        Assert.Equal(2, lastSeq);
    }

    [Fact]
    public async Task SseStreamClient_StreamFramesAsync_PropagatesLastEventIdAndSinceSeqOnReconnect()
    {
        int callCount = 0;
        var handler = new RecordingHandler((_, _) =>
        {
            callCount++;
            var body = callCount == 1
                ? ":ping\nid: 10\ndata: {\"seq\":10}\n\n"
                : "id: 11\ndata: {\"seq\":11}\n\n";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(body, Encoding.UTF8, "text/event-stream")
            });
        });

        using var http = new HttpClient(handler);
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        var received = new List<SseFrame>();

        await foreach (var frame in SseStreamClient.StreamFramesAsync(
            http,
            new Uri("http://127.0.0.1:8775/api/stream/events"),
            sequenceSelector: f => f.Data.Contains("10") ? 10 : 11,
            initialBackoff: TimeSpan.FromMilliseconds(10),
            maxBackoff: TimeSpan.FromMilliseconds(50),
            cancellationToken: cts.Token))
        {
            received.Add(frame);
            if (received.Count == 2)
                break;
        }

        Assert.Equal(2, received.Count);
        Assert.Equal(2, handler.RequestedUris.Count);
        Assert.Contains("since_seq=10", handler.RequestedUris[1].Query);
        Assert.Equal("10", handler.LastEventIds[1]);
    }

    [Fact]
    public async Task DaemonHttpClientBase_SendsBearerAuth_JsonContentType_MultipartFile_AndEnforcesStatusCode()
    {
        var handler = new RecordingHandler((req, _) =>
        {
            if (req.RequestUri?.AbsolutePath == "/api/fail")
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.InternalServerError));
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"status":"ok","echo":"pong"}""", Encoding.UTF8, "application/json")
            });
        });

        using var http = new HttpClient(handler);
        await using var client = new TestDaemonClient(new Uri("http://127.0.0.1:8775"), http, authToken: "secret-token-123");

        var postRes = await client.PostPingAsync(new SamplePingRequest("hello"));
        Assert.Equal("ok", postRes.Status);
        Assert.Equal("Bearer secret-token-123", handler.LastAuthHeader);
        Assert.Equal("application/json", handler.LastContentType);
        Assert.Contains("\"message\":\"hello\"", handler.LastBody);

        await using var fileStream = new MemoryStream(Encoding.UTF8.GetBytes("%PDF-1.4 fake pdf"));
        var uploadRes = await client.UploadAsync(fileStream, "paper.pdf");
        Assert.Equal("pong", uploadRes.Echo);
        Assert.Equal("multipart/form-data", handler.LastContentType);
        Assert.Contains("filename=paper.pdf", handler.LastBody);

        using var badResponse = new HttpResponseMessage(HttpStatusCode.BadRequest);
        await Assert.ThrowsAsync<HttpRequestException>(() =>
            DaemonHttpClientBase.ReadRequiredJsonBodyAsync(badResponse, FoundationTestJsonContext.Default.SamplePingResponse));
    }
}
