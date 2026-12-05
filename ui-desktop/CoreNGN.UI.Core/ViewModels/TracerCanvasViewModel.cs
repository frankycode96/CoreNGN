using System.Collections.ObjectModel;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;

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
/// Also keeps a rolling event log for the panel below the canvas and owns <see cref="TimeTravelViewModel"/>
/// when wired to a live <see cref="ICoreNgnApiClient"/>.
/// </summary>
public class TracerCanvasViewModel : ObservableObject
{
    private readonly ICoreNgnApiClient? _client;
    private readonly IUiDispatcher _dispatcher;

    /// <summary>True when wired to a live <see cref="ICoreNgnApiClient"/>.</summary>
    public bool HasClient => _client is not null;

    /// <summary>Real Time-Travel state inspector bound to the same <see cref="ICoreNgnApiClient"/>.</summary>
    public TimeTravelViewModel? TimeTravel { get; }

    /// <param name="client">Optional daemon client for time-travel actions; null in pure state-machine tests.</param>
    /// <param name="dispatcher">Optional UI thread dispatcher (defaults to <see cref="ImmediateUiDispatcher"/>).</param>
    public TracerCanvasViewModel(ICoreNgnApiClient? client = null, IUiDispatcher? dispatcher = null)
    {
        _client = client;
        _dispatcher = dispatcher ?? ImmediateUiDispatcher.Instance;
        if (client is not null)
            TimeTravel = new TimeTravelViewModel(client, _dispatcher);

        ApproveAndResumeCommand = new AsyncRelayCommand(ApproveAndConsolidateAsync, CanExecuteTimeTravel);
        ForceRetryCommand = new AsyncRelayCommand(ForceRetryAsync, CanExecuteTimeTravel);
        AbortPipelineCommand = new AsyncRelayCommand(AbortPipelineAsync, CanExecuteTimeTravel);
        InterceptActiveThreadCommand = new AsyncRelayCommand(InterceptActiveThreadAsync, CanInterceptActiveThread);
        DismissErrorCommand = new RelayCommand(() => ErrorMessage = null);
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
        private set
        {
            if (SetProperty(ref _activeThreadId, value))
            {
                if (TimeTravel is not null && !string.IsNullOrEmpty(value))
                    TimeTravel.ActiveThreadId = value;
                NotifyTimeTravelCommandsCanExecute();
            }
        }
    }

    private int _lastRoundsUsed;

    /// <summary>Most recent subworker rounds_used count parsed from a <c>subworker_round</c> event.</summary>
    public int LastRoundsUsed
    {
        get => _lastRoundsUsed;
        private set => SetProperty(ref _lastRoundsUsed, value);
    }

    private bool _isBusy;

    public bool IsBusy
    {
        get => _isBusy;
        private set
        {
            if (SetProperty(ref _isBusy, value))
                NotifyTimeTravelCommandsCanExecute();
        }
    }

    private string? _errorMessage;

    public string? ErrorMessage
    {
        get => _errorMessage;
        set
        {
            if (SetProperty(ref _errorMessage, value))
                OnPropertyChanged(nameof(HasError));
        }
    }

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    public bool IsEmpty => EventLog.Count == 0;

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
                NotifyTimeTravelCommandsCanExecute();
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
    public IAsyncRelayCommand ApproveAndResumeCommand { get; }

    /// <summary>Force a retry: resume with operator feedback notes so the SubWorker regenerates.</summary>
    public IAsyncRelayCommand ForceRetryCommand { get; }

    /// <summary>Abort the intercepted thread entirely (macro-FSM restarts from scratch).</summary>
    public IAsyncRelayCommand AbortPipelineCommand { get; }

    /// <summary>Intercept the currently active pipeline thread.</summary>
    public IAsyncRelayCommand InterceptActiveThreadCommand { get; }

    public IRelayCommand DismissErrorCommand { get; }

    private bool CanExecuteTimeTravel() => !IsBusy && IsIntercepted && !string.IsNullOrEmpty(ActiveThreadId);

    private bool CanInterceptActiveThread() => !IsBusy && !IsIntercepted && !string.IsNullOrEmpty(ActiveThreadId) && _client is not null;

    private void NotifyTimeTravelCommandsCanExecute()
    {
        ApproveAndResumeCommand.NotifyCanExecuteChanged();
        ForceRetryCommand.NotifyCanExecuteChanged();
        AbortPipelineCommand.NotifyCanExecuteChanged();
        InterceptActiveThreadCommand.NotifyCanExecuteChanged();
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
                var roundsInt = evt.RoundsUsed ?? GetPayloadInt(evt, "rounds_used");
                var roundsText = evt.RoundsUsed?.ToString(CultureInfo.InvariantCulture)
                                 ?? GetPayloadString(evt, "rounds_used")
                                 ?? roundsInt.ToString(CultureInfo.InvariantCulture);
                LastRoundsUsed = roundsInt;
                var subNode = Nodes.FirstOrDefault(n => n.Name == "SubWorker_Node");
                if (subNode is not null)
                    subNode.LastEventSummary = $"rounds={roundsText}";
                AppendLog($"↻ subworker round {roundsText} (thread {evt.ThreadId})");
                break;

            case "memory_transaction":
                AppendLog($"💾 memory transaction on thread {evt.ThreadId}");
                break;

            default:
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

    /// <summary>Requests an intercept pause on the currently active pipeline thread.</summary>
    public async Task InterceptActiveThreadAsync(CancellationToken cancellationToken = default)
    {
        if (_client is null || string.IsNullOrEmpty(ActiveThreadId))
            return;

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            await _client.InterceptAsync(new InterceptRequest { ThreadId = ActiveThreadId, Reason = "Operator intercept" }, cancellationToken).ConfigureAwait(false);
            AppendLog($"⏸ intercept requested for thread {ActiveThreadId}");
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Intercept failed: {ex.Message}";
            AppendLog($"⚠ intercept failed: {ex.Message}");
        }
        finally
        {
            IsBusy = false;
        }
    }

    /// <summary>Approve &amp; consolidate: resumes the thread with the (possibly edited) draft.</summary>
    public async Task ApproveAndConsolidateAsync(CancellationToken cancellationToken = default)
    {
        if (!IsIntercepted || string.IsNullOrEmpty(ActiveThreadId))
            return;

        var action = "resume";
        AppendLog($"✔ approve & consolidate: resuming thread {ActiveThreadId} (draft edited by operator)");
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
        {
            ClearInterceptState();
            return;
        }

        IsBusy = true;
        ErrorMessage = null;
        try
        {
            await _client.ResumeAsync(new ResumeRequest { ThreadId = ActiveThreadId!, Action = action }, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            ErrorMessage = $"Time-travel {action} failed: {ex.Message}";
            AppendLog($"⚠ time-travel {action} failed: {ex.Message}");
        }
        finally
        {
            IsBusy = false;
        }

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
    // Node state machine internals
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
            return;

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
        var wasEmpty = EventLog.Count == 0;
        EventLog.Add(line);
        while (EventLog.Count > MaxLogEntries)
            EventLog.RemoveAt(0);
        if (wasEmpty)
            OnPropertyChanged(nameof(IsEmpty));
    }

    private static int GetPayloadInt(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return 0;

        if (node is JsonValue val)
        {
            if (val.TryGetValue<int>(out var i))
                return i;
            if (val.TryGetValue<long>(out var l))
                return (int)l;
            if (val.TryGetValue<double>(out var d))
                return (int)d;
            if (val.TryGetValue<string>(out var s) && int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed))
                return parsed;
            if (val.TryGetValue<JsonElement>(out var elem))
            {
                if (elem.ValueKind == JsonValueKind.Number && elem.TryGetInt32(out var ei))
                    return ei;
                if (elem.ValueKind == JsonValueKind.String && int.TryParse(elem.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var es))
                    return es;
            }
        }

        return 0;
    }

    private static double GetPayloadDouble(TracerEvent evt, string key) =>
        GetPayloadDoubleOrNull(evt, key) ?? 0;

    private static double? GetPayloadDoubleOrNull(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return null;

        if (node is JsonValue val)
        {
            if (val.TryGetValue<double>(out var d))
                return d;
            if (val.TryGetValue<int>(out var i))
                return i;
            if (val.TryGetValue<long>(out var l))
                return l;
            if (val.TryGetValue<string>(out var s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed))
                return parsed;
            if (val.TryGetValue<JsonElement>(out var elem))
            {
                if (elem.ValueKind == JsonValueKind.Number && elem.TryGetDouble(out var ed))
                    return ed;
                if (elem.ValueKind == JsonValueKind.String && double.TryParse(elem.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var es))
                    return es;
            }
        }

        return null;
    }

    private static string? GetPayloadString(TracerEvent evt, string key)
    {
        if (evt.Payload?[key] is not JsonNode node)
            return null;

        if (node is JsonValue val)
        {
            if (val.TryGetValue<string>(out var s))
                return s;
            if (val.TryGetValue<int>(out var i))
                return i.ToString(CultureInfo.InvariantCulture);
            if (val.TryGetValue<long>(out var l))
                return l.ToString(CultureInfo.InvariantCulture);
            if (val.TryGetValue<double>(out var d))
                return d.ToString(CultureInfo.InvariantCulture);
            if (val.TryGetValue<bool>(out var b))
                return b ? "true" : "false";
            if (val.TryGetValue<JsonElement>(out var elem))
            {
                return elem.ValueKind switch
                {
                    JsonValueKind.String => elem.GetString(),
                    JsonValueKind.Number => elem.GetRawText(),
                    JsonValueKind.True => "true",
                    JsonValueKind.False => "false",
                    JsonValueKind.Null => null,
                    _ => elem.ToString(),
                };
            }
        }

        return node.ToJsonString().Trim('"');
    }
}

/// <summary>Alias subclass of <see cref="TracerCanvasViewModel"/> for callers referencing <c>TracerViewModel</c>.</summary>
public class TracerViewModel : TracerCanvasViewModel
{
    public TracerViewModel(ICoreNgnApiClient? client = null, IUiDispatcher? dispatcher = null)
        : base(client, dispatcher)
    {
    }
}
