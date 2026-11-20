using System.Globalization;
using System.Text.Json.Nodes;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>Covers the 4-node DAG state machine driven by live tracer events, integer rounds_used, and time-travel client calls.</summary>
public class TracerCanvasViewModelTests
{
    private static TracerEvent Event(string type, string? node = null, string status = "ok", JsonNode? payload = null) => new()
    {
        EventType = type,
        NodeName = node,
        Status = status,
        ThreadId = "thread-1",
        Payload = payload,
    };

    [Fact]
    public void Ctor_ExposesFourNodesInPipelineOrder()
    {
        var vm = new TracerCanvasViewModel();

        Assert.Equal(["Context_Loader", "SubWorker_Node", "System1_Gatekeeper", "Episodic_Consolidator"],
            vm.Nodes.Select(n => n.Name));
        Assert.All(vm.Nodes, n => Assert.Equal(NodeState.Idle, n.State));
    }

    [Theory]
    [InlineData("Context_Loader")]
    [InlineData("SubWorker_Node")]
    [InlineData("System1_Gatekeeper")]
    [InlineData("Episodic_Consolidator")]
    public void NodeTransition_Entered_SetsRunning(string node)
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("node_transition", node, status: "entered"));

        Assert.Equal(NodeState.Running, vm.Nodes.Single(n => n.Name == node).State);
    }

    [Theory]
    [InlineData("completed", NodeState.Completed)]
    [InlineData("error", NodeState.Failed)]
    public void NodeTransition_CompletedAndError_MapToFinalStates(string status, NodeState expected)
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("node_transition", "Context_Loader", status: status));

        Assert.Equal(expected, vm.Nodes.Single(n => n.Name == "Context_Loader").State);
    }

    [Fact]
    public void NodeTransition_UnknownNodeName_IsIgnored()
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("node_transition", "Ghost_Node", status: "entered"));

        Assert.All(vm.Nodes, n => Assert.Equal(NodeState.Idle, n.State));
    }

    [Fact]
    public void SubworkerRound_HandlesIntegerAndStringRoundsUsedWithoutThrowing()
    {
        var vm = new TracerViewModel(new FakeCoreNgnApiClient());

        // Backend app.py sends integer rounds_used: {"rounds_used": 3, "converged_noul": 0.92}
        vm.ApplyEvent(Event("subworker_round", "SubWorker_Node", payload: JsonNode.Parse("""{"rounds_used":3,"converged_noul":0.92}""")));

        Assert.Equal(3, vm.LastRoundsUsed);
        Assert.Equal("rounds=3", vm.Nodes.Single(n => n.Name == "SubWorker_Node").LastEventSummary);
        Assert.Contains(vm.EventLog, l => l.Contains("subworker round 3"));

        // Also handles string rounds_used
        vm.ApplyEvent(Event("subworker_round", "SubWorker_Node", payload: JsonNode.Parse("""{"rounds_used":"5"}""")));
        Assert.Equal(5, vm.LastRoundsUsed);
        Assert.Equal("rounds=5", vm.Nodes.Single(n => n.Name == "SubWorker_Node").LastEventSummary);
    }

    [Fact]
    public void InterceptPaused_SetsPausedIntercepted()
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        Assert.Equal(NodeState.PausedIntercepted, vm.Nodes.Single(n => n.Name == "System1_Gatekeeper").State);
    }

    [Fact]
    public void TimeTravelResumed_ResetsAllNodesToIdle()
    {
        var vm = new TracerCanvasViewModel();
        vm.ApplyEvent(Event("node_transition", "Context_Loader", status: "entered"));
        vm.ApplyEvent(Event("intercept_paused", "SubWorker_Node"));

        vm.ApplyEvent(Event("time_travel_resumed", status: "resumed"));

        Assert.All(vm.Nodes, n => Assert.Equal(NodeState.Idle, n.State));
    }

    [Fact]
    public void GatekeeperVerdict_SetsSummaryAndLogsRejected()
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("gatekeeper_verdict", status: "rejected", payload: JsonNode.Parse("""{"score":0.42,"action":"reject"}""")));
        var expected = $"score={0.42.ToString(CultureInfo.CurrentCulture)}, action=reject";
        Assert.Equal(expected, vm.Nodes.Single(n => n.Name == "System1_Gatekeeper").LastEventSummary);
        Assert.Contains(vm.EventLog, line => line.Contains("REJECTED"));
    }

    [Fact]
    public void IsPulsing_TrueWhileNodeRunningOrPaused()
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("node_transition", "Context_Loader", status: "entered"));
        Assert.True(vm.IsPulsing);

        vm.Reset();
        Assert.False(vm.IsPulsing);

        vm.ApplyEvent(Event("intercept_paused", "SubWorker_Node"));
        Assert.True(vm.IsPulsing);
    }

    [Fact]
    public void EventTick_IncrementsOnAppliedEvents_NotOnHeartbeat()
    {
        var vm = new TracerCanvasViewModel();

        vm.ApplyEvent(Event("node_transition", "Context_Loader", status: "entered"));
        Assert.Equal(1, vm.EventTick);

        vm.ApplyEvent(Event("heartbeat"));
        Assert.Equal(1, vm.EventTick);

        vm.ApplyEvent(Event("gatekeeper_verdict", payload: JsonNode.Parse("""{"score":0.9,"action":"pass"}""")));
        Assert.Equal(2, vm.EventTick);
    }

    [Fact]
    public void Reset_ClearsAllStatesAndPulse()
    {
        var vm = new TracerCanvasViewModel();
        vm.ApplyEvent(Event("node_transition", "Context_Loader", status: "entered"));
        vm.ApplyEvent(Event("node_transition", "SubWorker_Node", status: "error"));

        vm.Reset();

        Assert.All(vm.Nodes, n => Assert.Equal(NodeState.Idle, n.State));
        Assert.False(vm.IsPulsing);
    }

    [Fact]
    public void EventLog_IsCappedAtTwoHundredEntries()
    {
        var vm = new TracerCanvasViewModel();

        for (var i = 0; i < 250; i++)
            vm.ApplyEvent(Event("node_transition", "Context_Loader", status: "entered"));

        Assert.Equal(200, vm.EventLog.Count);
    }

    // ------------------------------------------------------------------
    // Phase D: time-travel intercept & operator actions
    // ------------------------------------------------------------------

    [Fact]
    public void InterceptPaused_PopulatesDraftFromCandidateArtifact()
    {
        var vm = new TracerCanvasViewModel();
        vm.ApplyEvent(Event("node_transition", "SubWorker_Node", status: "completed", payload: JsonNode.Parse("""{"candidate_artifact":"def f(): pass"}""")));

        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        Assert.True(vm.IsIntercepted);
        Assert.Equal(NodeState.PausedIntercepted, vm.Nodes.Single(n => n.Name == "System1_Gatekeeper").State);
        Assert.Equal("def f(): pass", vm.InterceptCandidateDraft);
    }

    [Fact]
    public void InterceptPaused_ExplicitDraftKeyWinsOverArtifact()
    {
        var vm = new TracerCanvasViewModel();
        vm.ApplyEvent(Event("node_transition", "SubWorker_Node", status: "completed", payload: JsonNode.Parse("""{"candidate_artifact":"old-draft"}""")));

        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper", payload: JsonNode.Parse("""{"draft":"new-draft","reason":"low score"}""")));

        Assert.Equal("new-draft", vm.InterceptCandidateDraft);
    }

    [Fact]
    public void TimeTravelCommands_CannotExecute_UntilIntercepted()
    {
        var client = new FakeCoreNgnApiClient();
        var vm = new TracerCanvasViewModel(client);

        Assert.False(vm.ApproveAndResumeCommand.CanExecute(null));
        Assert.False(vm.ForceRetryCommand.CanExecute(null));
        Assert.False(vm.AbortPipelineCommand.CanExecute(null));

        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        Assert.True(vm.ApproveAndResumeCommand.CanExecute(null));
        Assert.True(vm.ForceRetryCommand.CanExecute(null));
        Assert.True(vm.AbortPipelineCommand.CanExecute(null));
    }

    [Fact]
    public async Task Approve_SendsResumeActionAndClearsInterceptState()
    {
        var client = new FakeCoreNgnApiClient();
        var vm = new TracerCanvasViewModel(client);
        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        await vm.ApproveAndResumeCommand.ExecuteAsync(null);

        Assert.NotNull(client.LastResumeRequest);
        Assert.Equal("resume", client.LastResumeRequest!.Action);
        Assert.Equal("thread-1", client.LastResumeRequest.ThreadId);
        Assert.False(vm.IsIntercepted);
    }

    [Fact]
    public async Task ForceRetry_SendsRetryActionWithOperatorFeedback()
    {
        var client = new FakeCoreNgnApiClient();
        var vm = new TracerCanvasViewModel(client) { OperatorFeedback = "tighten the retry loop" };
        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        await vm.ForceRetryCommand.ExecuteAsync(null);

        Assert.Equal("retry", client.LastResumeRequest!.Action);
        Assert.Contains(vm.EventLog, l => l.Contains("tighten the retry loop"));
    }

    [Fact]
    public async Task Abort_SendsAbortAction()
    {
        var client = new FakeCoreNgnApiClient();
        var vm = new TracerCanvasViewModel(client);
        vm.ApplyEvent(Event("intercept_paused", "System1_Gatekeeper"));

        await vm.AbortPipelineCommand.ExecuteAsync(null);

        Assert.Equal("abort", client.LastResumeRequest!.Action);
        Assert.False(vm.IsIntercepted);
    }
}
