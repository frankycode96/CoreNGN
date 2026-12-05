using System.Net;
using System.Text;
using System.Text.Json;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>
/// Unit tests for <see cref="CoreNgnApiClient"/> and <see cref="CoreNgnJsonContext"/>:
/// source-gen serialization of <c>List&lt;MemoryFactDto&gt;</c> and <c>List&lt;MemoryEpisodeDto&gt;</c>,
/// <c>rounds_used</c> integer/string handling, sequence number reset on daemon restart,
/// <c>ws://</c> and <c>wss://</c> URI derivation, welcome envelope parsing, and REST endpoints.
/// </summary>
public class CoreNgnApiClientTests
{
    private sealed class StubHttpMessageHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _responder;

        public Uri? LastRequestUri { get; private set; }
        public HttpMethod? LastMethod { get; private set; }
        public string? LastRequestBody { get; private set; }

        public StubHttpMessageHandler(Func<HttpRequestMessage, HttpResponseMessage> responder) =>
            _responder = responder;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            LastRequestUri = request.RequestUri;
            LastMethod = request.Method;
            if (request.Content is not null)
                LastRequestBody = await request.Content.ReadAsStringAsync(cancellationToken);

            return _responder(request);
        }
    }

    [Fact]
    public async Task ProjectRegistrationRefreshesRegistryWithoutIndexing()
    {
        const string project = """
            {"id":"project:1","name":"Demo","root":"/projects/demo","available":true,"graph_state":"unindexed"}
            """;
        var calls = new List<string>();
        var handler = new StubHttpMessageHandler(request =>
        {
            calls.Add($"{request.Method} {request.RequestUri!.AbsolutePath}");
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(request.Method == HttpMethod.Get ? $"[{project}]" : project, Encoding.UTF8, "application/json"),
            };
        });
        using var http = new HttpClient(handler);
        await using var client = new CoreNgnApiClient(http, new Uri("http://localhost:8766"));
        var vm = new GraphExplorerViewModel(client) { ProjectNameInput = "Demo", ProjectRootInput = "/projects/demo" };

        await vm.RegisterProjectCommand.ExecuteAsync(null);

        Assert.Equal(["POST /projects", "GET /projects"], calls);
        using var body = JsonDocument.Parse(handler.LastRequestBody!);
        Assert.Equal("Demo", body.RootElement.GetProperty("name").GetString());
        Assert.Equal("/projects/demo", body.RootElement.GetProperty("root").GetString());
        Assert.Equal("Code not indexed", vm.SelectedProject?.GraphStateLabel);
        Assert.Equal("Folder available", vm.SelectedProject?.AvailabilityLabel);
    }

    [Fact]
    public async Task ProjectMoveRequiresConfirmationOfCurrentTargetAndKeepsIdentity()
    {
        const string moved = """
            {"id":"project:1","name":"Demo","root":"/projects/new","available":true,"graph_state":"stale"}
            """;
        var calls = new List<(HttpMethod Method, string Path)>();
        var handler = new StubHttpMessageHandler(request =>
        {
            calls.Add((request.Method, Uri.UnescapeDataString(request.RequestUri!.AbsolutePath)));
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(request.Method == HttpMethod.Get ? $"[{moved}]" : moved, Encoding.UTF8, "application/json"),
            };
        });
        using var http = new HttpClient(handler);
        await using var client = new CoreNgnApiClient(http, new Uri("http://localhost:8766"));
        var vm = new GraphExplorerViewModel(client)
        {
            SelectedProject = new ProjectDto { Id = "project:1", Name = "Demo", Root = "/projects/old", GraphState = "stale" },
            ProjectRootInput = "/projects/draft",
        };
        Assert.Equal("Folder unavailable", vm.SelectedProject?.AvailabilityLabel);
        vm.MoveProjectCommand.Execute(null);
        Assert.Contains("/projects/old to /projects/draft", vm.ProjectMovePrompt);
        vm.ProjectRootInput = "/projects/new";
        await vm.ConfirmProjectMoveCommand.ExecuteAsync(null);
        Assert.Empty(calls);

        vm.MoveProjectCommand.Execute(null);
        Assert.Contains("/projects/old to /projects/new", vm.ProjectMovePrompt);
        await vm.ConfirmProjectMoveCommand.ExecuteAsync(null);
        Assert.Equal([(HttpMethod.Patch, "/projects/project:1/root"), (HttpMethod.Get, "/projects")], calls);
        using var body = JsonDocument.Parse(handler.LastRequestBody!);
        Assert.Equal("/projects/new", body.RootElement.GetProperty("root").GetString());
        Assert.Equal("project:1", vm.SelectedProject?.Id);
        Assert.Equal("Index needs updating", vm.SelectedProject?.GraphStateLabel);
    }

    [Fact]
    public void ResolveDefaultBaseUri_DefaultsToPort8766()
    {
        var prevUrl = Environment.GetEnvironmentVariable("CORENGN_URL");
        var prevDaemonUrl = Environment.GetEnvironmentVariable("CORENGN_DAEMON_URL");
        var prevPort = Environment.GetEnvironmentVariable("CORENGN_PORT");
        try
        {
            Environment.SetEnvironmentVariable("CORENGN_URL", null);
            Environment.SetEnvironmentVariable("CORENGN_DAEMON_URL", null);
            Environment.SetEnvironmentVariable("CORENGN_PORT", null);

            var uri = CoreNgnApiClient.ResolveDefaultBaseUri();
            Assert.Equal("http://127.0.0.1:8766/", uri.ToString());
        }
        finally
        {
            Environment.SetEnvironmentVariable("CORENGN_URL", prevUrl);
            Environment.SetEnvironmentVariable("CORENGN_DAEMON_URL", prevDaemonUrl);
            Environment.SetEnvironmentVariable("CORENGN_PORT", prevPort);
        }
    }

    [Theory]
    [InlineData("http://127.0.0.1:8766", "/ws/tracer", "ws://127.0.0.1:8766/ws/tracer")]
    [InlineData("https://127.0.0.1:8766", "/ws/tracer", "wss://127.0.0.1:8766/ws/tracer")]
    [InlineData("http://localhost:8766/", "/ws", "ws://localhost:8766/ws")]
    public void BuildWebSocketUri_DerivesWsAndWssSchemesViaUriBuilder(string baseUrl, string path, string expected)
    {
        var wsUri = CoreNgnApiClient.BuildWebSocketUri(new Uri(baseUrl), path);

        Assert.Equal(expected, wsUri.ToString());
    }

    [Fact]
    public void CoreNgnJsonContext_SerializesAndDeserializesFactAndEpisodeLists()
    {
        const string factsJson = """
            [
              {"id":1,"repo_identifier":"corengn","git_branch":"main","category":"user-preferences","key":"theme","value_json":"\"dark\"","memory_type":"PREFERENCE","pinned":true,"access_count":4,"updated_at":"2026-11-20T12:00:00Z"},
              {"id":2,"repo_identifier":"corengn","git_branch":"main","category":"project-conventions","key":"lang","value_json":"\"en\"","memory_type":"RULE","pinned":false,"access_count":1,"updated_at":"2026-11-20T12:05:00Z"}
            ]
            """;

        var facts = JsonSerializer.Deserialize(factsJson, CoreNgnJsonContext.Default.ListMemoryFactDto);
        Assert.NotNull(facts);
        Assert.Equal(2, facts!.Count);
        Assert.Equal("theme", facts[0].Key);
        Assert.True(facts[0].Pinned);

        // Also verify Options-based deserialization does not throw NotSupportedException
        var factsViaOptions = JsonSerializer.Deserialize<List<MemoryFactDto>>(factsJson, CoreNgnJsonContext.Default.Options);
        Assert.NotNull(factsViaOptions);
        Assert.Equal(2, factsViaOptions!.Count);

        const string episodesJson = """
            [
              {"id":10,"repo_identifier":"corengn","git_branch":"main","task":"fix deadlock","final_artifact":"released lock","tags":["sqlite","wal"],"quality_score":0.95,"pinned":false,"created_at":"2026-11-20T12:10:00Z","hybrid_score":0.88}
            ]
            """;

        var episodes = JsonSerializer.Deserialize(episodesJson, CoreNgnJsonContext.Default.ListMemoryEpisodeDto);
        Assert.NotNull(episodes);
        Assert.Single(episodes!);
        Assert.Equal("fix deadlock", episodes[0].Task);
        Assert.Equal(0.95, episodes[0].QualityScore, precision: 3);

        var episodesViaOptions = JsonSerializer.Deserialize<List<MemoryEpisodeDto>>(episodesJson, CoreNgnJsonContext.Default.Options);
        Assert.NotNull(episodesViaOptions);
        Assert.Single(episodesViaOptions!);
    }

    [Theory]
    [InlineData("""{"rounds_used":3,"converged_noul":0.91}""", 3)]
    [InlineData("""{"rounds_used":"4","converged_noul":"0.85"}""", 4)]
    public void SubWorkerRoundPayloadDto_ReadsRoundsUsedFromIntOrString(string json, int expectedRounds)
    {
        var dto = JsonSerializer.Deserialize(json, CoreNgnJsonContext.Default.SubWorkerRoundPayloadDto);

        Assert.NotNull(dto);
        Assert.Equal(expectedRounds, dto!.RoundsUsed);
    }

    [Fact]
    public void TryParseWelcomeFrame_ChecksRootTypeProperty_AndIgnoresPayloadContainingWelcome()
    {
        const string normalEventWithWelcomeText = """
            {"type":"event","event_id":"e1","seq":5,"event_type":"node_transition","thread_id":"t1","node_name":"Context_Loader","status":"completed","payload":{"message":"welcome to CoreNGN"}}
            """;

        Assert.False(CoreNgnApiClient.TryParseWelcomeFrame(normalEventWithWelcomeText, out var notWelcome));
        Assert.Null(notWelcome);

        const string actualWelcomeFrame = """
            {"type":"welcome","version":"0.2.0","replay":[{"event_id":"e1","seq":1,"event_type":"node_transition","thread_id":"t1","node_name":"Context_Loader","status":"entered"}]}
            """;

        Assert.True(CoreNgnApiClient.TryParseWelcomeFrame(actualWelcomeFrame, out var welcome));
        Assert.NotNull(welcome);
        Assert.Single(welcome!.Replay!);
        Assert.Equal(1, welcome.Replay![0].Seq);
    }

    [Fact]
    public void TryAdvanceSequence_ResetsLastSeqWhenDaemonRestartsWithLowerSeq()
    {
        long lastSeq = -1;

        Assert.True(CoreNgnApiClient.TryAdvanceSequence(10, ref lastSeq));
        Assert.Equal(10, lastSeq);

        Assert.True(CoreNgnApiClient.TryAdvanceSequence(11, ref lastSeq));
        Assert.Equal(11, lastSeq);

        // Duplicate seq 11 from same daemon session is skipped
        Assert.False(CoreNgnApiClient.TryAdvanceSequence(11, ref lastSeq));
        Assert.Equal(11, lastSeq);

        // Daemon restarts and emits seq 1 (< 11): lastSeq resets and event 1 is accepted!
        Assert.True(CoreNgnApiClient.TryAdvanceSequence(1, ref lastSeq));
        Assert.Equal(1, lastSeq);

        // Next event seq 2 is accepted normally
        Assert.True(CoreNgnApiClient.TryAdvanceSequence(2, ref lastSeq));
        Assert.Equal(2, lastSeq);
    }

    [Fact]
    public async Task GetFactsAsync_UrlEncodesCategoryFilterAndDeserializesList()
    {
        var handler = new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(
                """[{"id":7,"category":"user/preferences","key":"editor","value_json":"\"nvim\"","pinned":true}]""",
                Encoding.UTF8,
                "application/json")
        });

        using var http = new HttpClient(handler);
        await using var client = new CoreNgnApiClient(http, new Uri("http://127.0.0.1:8766"));

        var facts = await client.GetFactsAsync(category: "user/preferences", limit: 25);

        Assert.Single(facts);
        Assert.Equal(7, facts[0].Id);
        Assert.NotNull(handler.LastRequestUri);
        Assert.Contains("category=user%2Fpreferences", handler.LastRequestUri!.Query);
        Assert.Contains("limit=25", handler.LastRequestUri.Query);
    }

    [Fact]
    public async Task ExplainAsync_And_ExplainPostAsync_SupportGetAndPostEndpoints()
    {
        const string explainJson = """
            {"query":"hybrid search","active_git_branch":"main","repo_identifier":"corengn","max_token_budget":299,"total_tokens_used":120,"bm25_weight":0.5,"vector_weight":0.5,"candidates":[{"rank":1,"tier":"episodic","identifier":"ep:1","final_hybrid_score":0.91,"estimated_token_cost":120,"included_in_budget":true}]}
            """;

        var handler = new StubHttpMessageHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(explainJson, Encoding.UTF8, "application/json")
        });

        using var http = new HttpClient(handler);
        await using var client = new CoreNgnApiClient(http, new Uri("http://127.0.0.1:8766"));

        var getReport = await client.ExplainAsync("hybrid search", topK: 5);
        Assert.Equal(HttpMethod.Get, handler.LastMethod);
        Assert.Contains("query=hybrid%20search", handler.LastRequestUri!.Query);
        Assert.Single(getReport.Candidates);

        var postReport = await client.ExplainPostAsync("hybrid search", topK: 5);
        Assert.Equal(HttpMethod.Post, handler.LastMethod);
        Assert.Equal("/memory/explain", handler.LastRequestUri.AbsolutePath);
        Assert.Contains("\"query\":\"hybrid search\"", handler.LastRequestBody);
        Assert.Single(postReport.Candidates);
    }
}
