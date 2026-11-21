using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

public class GraphExplorerViewModelTests
{
    [Fact]
    public async Task StateMachine_TransitionsThroughEmptyPopulatedLoadingStaleAndError()
    {
        var fake = new FakeCoreNgnApiClient();
        var vm = new GraphExplorerViewModel(fake);

        Assert.Equal(GraphLoadState.Idle, vm.State);

        await vm.LoadStatusAsync();
        Assert.Equal(GraphLoadState.Empty, vm.State);

        fake.GraphStatusStub = new GraphStatusResponse
        {
            Repos =
            [
                new GraphRepoSummaryDto { Scope = "demo123", Root = "/home/franco/Progetti/CoreNGN", NodesCount = 42, EdgesCount = 84 }
            ],
        };
        await vm.LoadStatusAsync();
        Assert.Equal(GraphLoadState.Populated, vm.State);
        Assert.Single(vm.IndexedRepos);

        vm.ApplyEvent(new TracerEvent { EventType = "graph_index", Status = "running" });
        Assert.Equal(GraphLoadState.Loading, vm.State);

        vm.ApplyEvent(new TracerEvent { EventType = "graph_index", Status = "ok" });
        Assert.Equal(GraphLoadState.Stale, vm.State);

        vm.ApplyEvent(new TracerEvent { EventType = "graph_index", Status = "error" });
        Assert.Equal(GraphLoadState.Error, vm.State);
        vm.DismissErrorCommand.Execute(null);
        Assert.Equal(GraphLoadState.Populated, vm.State);
    }

    [Fact]
    public async Task SearchInspectPathAndHtmlExport_PopulateCollectionsWithoutErrors()
    {
        var fake = new FakeCoreNgnApiClient
        {
            GraphSearchStub = new GraphSearchResponse
            {
                Scope = "demo",
                Query = "SQLiteWALPool",
                Nodes = [new GraphNodeDto { NodeId = "demo::pool", Label = "SQLiteWALPool", Kind = "class", Location = "engine.py:48" }],
            },
            GraphNeighborsStub = new GraphNeighborsResponse
            {
                Scope = "demo",
                Nodes = [new GraphNodeDto { NodeId = "demo::helper", Label = "PackHelper", Kind = "function", Location = "helpers.py:10" }],
            },
            GraphImpactStub = new GraphImpactResponse
            {
                Scope = "demo",
                Total = 1,
                Items = [new GraphImpactItemDto { Node = new GraphNodeDto { NodeId = "demo::api", Label = "CreateApp", Kind = "function" }, Depth = 1, ViaRelation = "calls" }],
            },
            GraphPathStub = new GraphPathResponse
            {
                Scope = "demo",
                Found = true,
                Depth = 2,
                Edges = [new GraphEdgeDto { Src = "a", Dst = "b", Relation = "calls" }],
            },
        };

        var vm = new GraphExplorerViewModel(fake);
        vm.SearchQuery = "SQLiteWALPool";
        await vm.SearchAsync();
        Assert.Equal(GraphLoadState.Populated, vm.State);
        Assert.Single(vm.SearchResults);
        Assert.Single(vm.UsesNodes);
        Assert.Single(vm.UsedByNodes);
        Assert.Single(vm.ImpactNodes);

        vm.PathFromNode = "BackendManager";
        vm.PathToNode = "Health";
        await vm.FindPathAsync();
        Assert.Single(vm.PathSteps);
        Assert.Contains("depth = 2", vm.PathSummary);

        string? exported = null;
        vm.HtmlExportReady += path => exported = path;
        await vm.OpenInteractiveGraphAsync();
        Assert.Equal("/tmp/graph_demo.html", vm.LastHtmlPath);
        Assert.Equal("/tmp/graph_demo.html", exported);
    }

    [Fact]
    public async Task DeleteAndPurge_RequireTwoStepConfirmationAndClearDisplayedGraph()
    {
        var fake = new FakeCoreNgnApiClient
        {
            GraphStatusStub = new GraphStatusResponse
            {
                Repos =
                [
                    new GraphRepoSummaryDto { Scope = "s1", Root = "/home/franco/Progetti/CoreNGN", NodesCount = 10, EdgesCount = 20 },
                    new GraphRepoSummaryDto { Scope = "s2", Root = "/home/franco/Progetti/asCoreNGN", NodesCount = 5, EdgesCount = 8 },
                ],
            },
        };
        var vm = new GraphExplorerViewModel(fake);
        await vm.LoadStatusAsync();
        Assert.Equal(2, vm.IndexedRepos.Count);

        // First click arms delete without calling API
        await vm.DeleteRepoAsync();
        Assert.True(vm.ConfirmNextDelete);
        Assert.Null(fake.LastDeletedGraphRepo);

        // Second click deletes s1 and refreshes status
        await vm.DeleteRepoAsync();
        Assert.False(vm.ConfirmNextDelete);
        Assert.Equal("s1", fake.LastDeletedGraphRepo);
        Assert.Single(vm.IndexedRepos);

        // First click arms purge, second click purges all remaining
        await vm.PurgeAllAsync();
        Assert.True(vm.ConfirmNextPurge);
        Assert.False(fake.PurgeAllGraphsCalled);

        await vm.PurgeAllAsync();
        Assert.False(vm.ConfirmNextPurge);
        Assert.True(fake.PurgeAllGraphsCalled);
        Assert.Empty(vm.IndexedRepos);
        Assert.Equal(GraphLoadState.Empty, vm.State);
    }
}
