using System.Text.Json.Serialization;

namespace CoreNGN.UI.Core.Models;

/// <summary>One frame of the real-time tracer event bus (WebSocket / SSE).</summary>
public sealed record TracerEvent
{
    public string EventId { get; init; } = "";

    /// <summary>Monotonically increasing sequence number.</summary>
    public long Seq { get; init; }

    public DateTimeOffset Timestamp { get; init; }

    /// <summary>"node_transition" | "gatekeeper_verdict" | "memory_transaction" | "subworker_round" | "intercept_paused" | "time_travel_resumed" | "heartbeat".</summary>
    public string EventType { get; init; } = "";

    public string ThreadId { get; init; } = "";

    /// <summary>Macro-FSM node name (e.g. "Context_Loader"); null for non-node events.</summary>
    public string? NodeName { get; init; }

    /// <summary>"ok" | "entered" | "completed" | "error" | "rejected" | ...</summary>
    public string Status { get; init; } = "ok";

    /// <summary>Optional top-level rounds_used when emitted at envelope level.</summary>
    [JsonNumberHandling(JsonNumberHandling.AllowReadingFromString)]
    public int? RoundsUsed { get; init; }

    /// <summary>Event-specific payload (task, error, score, action, rounds_used, ...).</summary>
    public System.Text.Json.Nodes.JsonNode? Payload { get; init; }
}

/// <summary>Typed payload for <c>subworker_round</c> events.</summary>
public sealed record SubWorkerRoundPayloadDto
{
    [JsonNumberHandling(JsonNumberHandling.AllowReadingFromString)]
    public int RoundsUsed { get; init; }

    [JsonNumberHandling(JsonNumberHandling.AllowReadingFromString)]
    public double ConvergedNoul { get; init; }
}

/// <summary>First frame sent by the tracer bus on connect: version + ring-buffer replay.</summary>
public sealed record WelcomeFrame
{
    /// <summary>"welcome".</summary>
    public string Type { get; init; } = "";

    public string? Version { get; init; }

    public List<TracerEvent>? Replay { get; init; }
}

/// <summary>Client command sent over the tracer WebSocket (ping / intercept / resume).</summary>
public sealed record WsCommand
{
    /// <summary>"ping" | "intercept" | "resume".</summary>
    public string Action { get; init; } = "";

    public string? ThreadId { get; init; }

    public string? Reason { get; init; }

    /// <summary>"resume" | "abort" (for the resume action).</summary>
    public string? ResumeAction { get; init; }
}

/// <summary>Periodic telemetry snapshot from <c>/telemetry/stream</c>.</summary>
public sealed record TelemetryMetrics
{
    public DateTimeOffset Timestamp { get; init; }

    /// <summary>CPU utilization percentage in [0, 100].</summary>
    public double CpuPercent { get; init; }

    public long MemoryBytes { get; init; }

    public double FsmTransitionsPerSec { get; init; }

    public double RecallLatencyMsP50 { get; init; }

    public double RecallLatencyMsP99 { get; init; }

    public int ActiveSessions { get; init; }

    /// <summary>Error rate in [0, 1].</summary>
    public double ErrorRate { get; init; }
}

/// <summary>One frame of the <c>/telemetry/stream</c> SSE stream.</summary>
public sealed record TelemetryStreamFrame
{
    public long Seq { get; init; }

    public TelemetryMetrics Metrics { get; init; } = new();
}
