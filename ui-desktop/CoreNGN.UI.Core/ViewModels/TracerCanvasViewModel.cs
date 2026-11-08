using System.Collections.ObjectModel;
using System.Text.Json.Nodes;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.ViewModels;

/// <summary>Lifecycle state of one macro-FSM node on the DAG canvas.</summary>
public enum NodeState
{
    Idle,
    Running,
    PausedIntercepted,
    Completed,
    Failed,
}

/// <summary>Observable wrapper for a single DAG node (name + live state).</summary>
public sealed class TracerNode : ObservableObject
{
    public string Name { get; init; } = "";
    public TracerNode(string name) => Name = name;

    private NodeState _state = NodeState.Idle;

    /// <summary>Current lifecycle state; drives fill/stroke on the canvas.</summary>
    public NodeState State
    {
        get => _state;
        set => SetProperty(ref _state, value);
    }

    /// <summary>Last event that changed this node (for tooltips).</summary>
    private string? _lastEventSummary;

    public string? LastEventSummary
    {
        get => _lastEventSummary;
        set => SetProperty(ref _lastEventSummary, value);
    }
}

/// <summary>
/// Drives the 4-node DAG canvas: Context_Loader → SubWorker_Node → System1_Gatekeeper → Episodic_Consolidator.
/// Consumes <see cref="TracerEvent"/> frames (via <see cref="ApplyEvent"/>) and transitions node states in real time.
/// Also keeps a rolling event log for the panel below the canvas.
/// Phase D: when an <c>intercept_paused</c> frame arrives, exposes the SubWorker candidate draft + Gatekeeper
/// evaluation details to the human operator and offers Approve / Force Retry / Abort commands wired to
/// <see cref="ICoreNgnApiClient.ResumeAsync"/> (time-travel resume/abort).
/// </summary>
public sealed class TracerCanvasViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient? _client;

    /// <param name="client">Optional daemon client for time-travel actions; null in pure state-machine tests.</param>
    public TracerCanvasViewModel(ICoreNgnApiClient? client = null)
    {
        _client = client;
        ApproveAndResumeCommand = new AsyncRelayCommand(ApproveAndConsolidateAsync, CanExecuteTimeTravel);
        ForceRetryCommand = new AsyncRelayCommand(ForceRetryAsync, CanExecuteTimeTravel);
        AbortPipelineCommand = new AsyncRelayCommand(AbortPipelineAsync, CanExecuteTimeTravel);
    }
    public IReadOnlyList<TracerNode> Nodes { get; } = new[]
    {
        new TracerNode("Context_Loader"),
        new TracerNode("SubWorker_Node"),
        new TracerNode("System1_Gatekeeper"),
        new TracerNode("Episodic_Consolidator"),
    };

    private bool _isPulsing;

    /// <summary>True while any node is Running or PausedIntercepted → canvas pulses.</summary>
    public bool IsPulsing
    {
        get => _isPulsing;
        private set => SetProperty(ref _isPulsing, value);
    }

    private long _eventTick;

    /// <summary>Monotonic counter bumped on every applied event (drives pulse animation restarts).</summary>
    public long EventTick
    {
        get => _eventTick;
        private set => SetProperty(ref _eventTick, value);
    }

    private string? _activeThreadId;

    /// <summary>Thread id of the most recent pipeline event (null until first event).</summary>
    public string? ActiveThreadId
    {
        get => _activeThreadId;
        private set => SetProperty(ref _activeThreadId, value);
    }

    // ------------------------------------------------------------------
    // Time-travel intercept state (Phase D)
    // ------------------------------------------------------------------

    private bool _isIntercepted;

    /// <summary>True while a pipeline thread is paused at an intercept point awaiting operator action.</summary>
    public bool IsIntercepted
    {
        get => _isIntercepted;
        private set
        {
            if (SetProperty(ref _isIntercepted, value))
                NotifyTimeTravelCommandsCanExecute(); // Approve / Retry / Abort enable/disable with the intercept state.
        }
    }

    /// <summary>SubWorker candidate draft shown in the inspection drawer; editable by the operator.</summary>
    private string _interceptCandidateDraft = "";

    public string InterceptCandidateDraft
    {
        get => _interceptCandidateDraft;
        set => SetProperty(ref _interceptCandidateDraft, value);
    }

    /// <summary>Operator notes attached to a Force Retry action.</summary>
    private string _operatorFeedback = "";

    public string OperatorFeedback
    {
        get => _operatorFeedback;
        set => SetProperty(ref _operatorFeedback, value);
    }

    /// <summary>Gatekeeper score from the latest <c>gatekeeper_verdict</c> payload (null until first verdict).</summary>
    private double? _gatekeeperScore;

    public double? GatekeeperScore
    {
        get => _gatekeeperScore;
        private set => SetProperty(ref _gatekeeperScore, value);
    }

    /// <summary>Noul convergence score from the latest <c>gatekeeper_verdict</c> payload.</summary>
    private double? _gatekeeperNoul;

    public double? GatekeeperNoul
    {
        get => _gatekeeperNoul;
        private set => SetProperty(ref _gatekeeperNoul, value);
    }
    /// <summary>Gatekeeper compliance verdict ("PASSED" / "REJECTED") from the latest <c>gatekeeper_verdict</c>.</summary>
    private string _gatekeeperCompliance = "";

    public string GatekeeperCompliance
    {
        get => _gatekeeperCompliance;
        private set => SetProperty(ref _gatekeeperCompliance, value);
    }

    /// <summary>AST validation report surfaced by the daemon (empty when no AST check ran).</summary>
    private string _astValidationReport = "";

    public string AstValidationReport
    {
        get => _astValidationReport;
        private set => SetProperty(ref _astValidationReport, value);
    }

    // ------------------------------------------------------------------
    // Time-travel operator commands (Phase D)
    // ------------------------------------------------------------------

    /// <summary>Approve the (possibly hand-edited) draft and resume the pipeline to consolidate.</summary>
    public IAsyncRelayCommand ApproveAndResumeCommand { get; } = null!;

    /// <summary>Force a retry: resume with operator feedback notes so the SubWorker regenerates.</summary>
    public IAsyncRelayCommand ForceRetryCommand { get; } = null!;

    /// <summary>Abort the intercepted thread entirely (macro-FSM restarts from scratch).</summary>
    public IAsyncRelayCommand AbortPipelineCommand { get; } = null!;

    private bool CanExecuteTimeTravel() => IsIntercepted && !string.IsNullOrEmpty(ActiveThreadId);
    private void NotifyTimeTravelCommandsCanExecute()
    {
        ApproveAndResumeCommand.NotifyCanExecuteChanged();
        ForceRetryCommand.NotifyCanExecuteChanged();
        AbortPipelineCommand.NotifyCanExecuteChanged();
    }

    // ------------------------------------------------------------------
    // Event pump
    // ------------------------------------------------------------------

    /// <summary>Rolling log of applied events (newest last), capped at 200 entries.</summary>
    public ObservableCollection<string> EventLog { get; } = new();

    private const int MaxLogEntries = 200;

    /// <summary>Last candidate artifact seen in any event payload (carried into the intercept drawer).</summary>
    private string? _lastCandidateArtifact;

    /// <summary>
    /// Applies one tracer event to the node state machine. Pure logic — unit-testable without a client.
    /// </summary>
    public void ApplyEvent(TracerEvent evt)
    {
        ArgumentNullException.ThrowIfNull(evt);

        if (!string.IsNullOrEmpty(evt.ThreadId))
            ActiveThreadId = evt.ThreadId;

        CapturePayloadArtifacts(evt);

        switch (evt.EventType)
        {
            case "node_transition":
                ApplyNodeTransition(evt);
                break;

            case "intercept_paused":
                SetNodeState(evt.NodeName, NodeState.PausedIntercepted);
                IsIntercepted = true;
                InterceptCandidateDraft = GetPayloadString(evt, "draft") ?? GetPayloadString(evt, "candidate_draft") ?? _lastCandidateArtifact ?? "";
                AppendLog($"⏸ intercept: pipeline paused at {(evt.NodeName ?? evt.ThreadId)}");
                break;

            case "time_travel_resumed" when evt.Status is "resumed" or "aborted":
                // A resume/abort restarts the macro-FSM from scratch.
                foreach (var node in Nodes)
                    node.State = NodeState.Idle;
                ClearInterceptState();
                AppendLog(evt.Status == "resumed" ? $"▶ time-travel resumed ({evt.ThreadId})" : $"✖ time-travel aborted ({evt.ThreadId})");
                break;

            case "gatekeeper_verdict":
                var verdictNode = Nodes.FirstOrDefault(n => n.Name == "System1_Gatekeeper");
                if (verdictNode is not null)
                    verdictNode.LastEventSummary = $"score={GetPayloadDouble(evt, "score")}, action={GetPayloadString(evt, "action")}";
                GatekeeperScore = GetPayloadDoubleOrNull(evt, "score");
                GatekeeperNoul = GetPayloadDoubleOrNull(evt, "noul");
                GatekeeperCompliance = evt.Status == "rejected" ? "REJECTED" : "PASSED";
                AppendLog($"⚖ gatekeeper: {(evt.Status == "rejected" ? "REJECTED" : "passed")} (thread {evt.ThreadId})");
                break;

            case "subworker_round":
                var subNode = Nodes.FirstOrDefault(n => n.Name == "SubWorker_Node");
                if (subNode is not null)
                    subNode.LastEventSummary = $"rounds={GetPayloadString(evt, "rounds_used")}";
                AppendLog($"↻ subworker round {GetPayloadString(evt, "rounds_used")} (thread {evt.ThreadId})");
                break;

            case "memory_transaction":
                AppendLog($"💾 memory transaction on thread {evt.ThreadId}");
                break;

            default: // heartbeat and unknown frames: log only.
                AppendLog($"{evt.EventType} ({evt.Status})");
                return;
        }

        EventTick++;
    }

    /// <summary>Resets all nodes to Idle (used when starting a fresh pipeline run).</summary>
    public void Reset()
    {
        foreach (var node in Nodes)
            node.State = NodeState.Idle;
        IsPulsing = false;
        ClearInterceptState();
    }

    // ------------------------------------------------------------------
    // Time-travel operator actions (Phase D)
    // ------------------------------------------------------------------

    /// <summary>Approve &amp; consolidate: resumes the thread with the (possibly edited) draft.</summary>
    public async Task ApproveAndConsolidateAsync(CancellationToken cancellationToken = default)
    {
        if (!IsIntercepted || string.IsNullOrEmpty(ActiveThreadId))
            return;

        var action = "resume";
        AppendLog($"✔ approve &amp; consolidate: resuming thread {ActiveThreadId} (draft edited by operator)");
        await SendResumeAsync(action, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Force retry: resumes with the operator's feedback notes so the SubWorker regenerates.</summary>
    public async Task ForceRetryAsync(CancellationToken cancellationToken = default)
    {
        if (!IsIntercepted || string.IsNullOrEmpty(ActiveThreadId))
            return;

        var action = "retry";
        AppendLog($"↻ force retry: thread {ActiveThreadId} — feedback: {(string.IsNullOrWhiteSpace(OperatorFeedback) ? "(none)" : OperatorFeedback)}");
        await SendResumeAsync(action, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Abort the intercepted thread; the macro-FSM restarts from scratch.</summary>
    public async Task AbortPipelineAsync(CancellationToken cancellationToken = default)
    {
        if (!IsIntercepted || string.IsNullOrEmpty(ActiveThreadId))
            return;

        var action = "abort";
        AppendLog($"✖ abort: thread {ActiveThreadId} aborted by operator");
        await SendResumeAsync(action, cancellationToken).ConfigureAwait(false);
    }

    private async Task SendResumeAsync(string action, CancellationToken cancellationToken)
    {
        if (_client is null)
            return; // pure state-machine mode (tests without a client): local state only.

        try
        {
            await _client.ResumeAsync(new ResumeRequest { ThreadId = ActiveThreadId!, Action = action }, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            AppendLog($"⚠ time-travel {action} failed: {ex.Message}");
        }

        // Optimistic local clear; the daemon's `time_travel_resumed` frame confirms and resets nodes.
        ClearInterceptState();
    }

    private void ClearInterceptState()
    {
        IsIntercepted = false;
        InterceptCandidateDraft = "";
        OperatorFeedback = "";
        AstValidationReport = "";
    }

    /// <summary>Carries candidate artifacts / AST reports out of event payloads into the intercept drawer.</summary>
    private void CapturePayloadArtifacts(TracerEvent evt)
    {
        var artifact = GetPayloadString(evt, "candidate_artifact");
        if (!string.IsNullOrEmpty(artifact))
            _lastCandidateArtifact = artifact;

        var astReport = GetPayloadString(evt, "ast_report") ?? GetPayloadString(evt, "ast_validation");
        if (!string.IsNullOrEmpty(astReport))
            AstValidationReport = astReport;
    }

    // ------------------------------------------------------------------
    // Node state machine internals (unchanged from Phase B)
    // ------------------------------------------------------------------

    private void ApplyNodeTransition(TracerEvent evt)
    {
        NodeState? newState = evt.Status switch
        {
            "entered" => NodeState.Running,
            "completed" => NodeState.Completed,
            "error" => NodeState.Failed,
            _ => null,
        };

        if (newState is null)
            return;

        SetNodeState(evt.NodeName, newState.Value);
        AppendLog($"{DescribeTransition(newState.Value)} {evt.NodeName}");
    }

    private void SetNodeState(string? nodeName, NodeState state)
    {
        var node = Nodes.FirstOrDefault(n => n.Name == nodeName);
        if (node is null)
            return; // event for an unknown node: ignore.

        node.State = state;
        RefreshPulse();
    }

    private void RefreshPulse()
    {
        IsPulsing = Nodes.Any(n => n.State is NodeState.Running or NodeState.PausedIntercepted);
    }

    private static string DescribeTransition(NodeState s) => s switch
    {
        NodeState.Running => "▶",
        NodeState.Completed => "✔",
        NodeState.Failed => "✖",
        _ => "•",
    };

    private void AppendLog(string line)
    {
        EventLog.Add(line);
        while (EventLog.Count > MaxLogEntries)
            EventLog.RemoveAt(0);
    }

    private static double GetPayloadDouble(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return 0;
        return node.GetValue<double>();
    }

    private static double? GetPayloadDoubleOrNull(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return null;
        return node.GetValue<double?>();
    }

    private static string? GetPayloadString(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return null;
        return node.GetValue<string>();
    }
}
