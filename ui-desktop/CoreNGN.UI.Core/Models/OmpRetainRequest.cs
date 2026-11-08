namespace CoreNGN.UI.Core.Models;

/// <summary><c>POST /retain</c> — OMP conversation-turn / FSM-artifact ingestion with System-1 gating.</summary>
public sealed record OmpRetainRequest
{
    public List<OmpConversationTurn>? Turns { get; init; }

    public string? Query { get; init; }

    public string? Task { get; init; }

    public string? Artifact { get; init; }

    /// <summary>"user-preferences" | "project-conventions" | "project-decisions".</summary>
    public string? MentalModel { get; init; }

    public string? Category { get; init; }

    public string? Key { get; init; }

    public System.Text.Json.Nodes.JsonNode? Value { get; init; }

    public string? RepoIdentifier { get; init; }

    public string? GitBranch { get; init; }

    /// <summary>Run System-1 gating before persistence.</summary>
    public bool AutoRetain { get; set; } = true;

    public bool Pinned { get; init; }

    public List<string>? Tags { get; init; }
}

/// <summary>A single conversation turn ingested via <c>POST /retain</c>.</summary>
public sealed record OmpConversationTurn
{
    public string Role { get; init; } = "";

    public string Content { get; init; } = "";

    public DateTimeOffset? Timestamp { get; init; }

    public System.Text.Json.Nodes.JsonNode? Metadata { get; init; }
}

/// <summary><c>/retain</c> acknowledgement with System-1 verdict detail.</summary>
public sealed record OmpRetainResponse
{
    public bool Retained { get; init; }

    public string MentalModel { get; init; } = "";

    /// <summary>"declarative" | "episodic".</summary>
    public string Tier { get; init; } = "";

    public int RecordId { get; init; }

    public string RepoIdentifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    /// <summary>Characters stripped by the System-1 reasoning scrubber.</summary>
    public int StrippedReasoningChars { get; init; }

    /// <summary>System-1 verdict detail (score, noul, action, ...).</summary>
    public System.Text.Json.Nodes.JsonNode? System1Verdict { get; init; }

    public DateTimeOffset RetainedAt { get; init; }
}
