namespace CoreNGN.UI.Core.Models;

/// <summary><c>GET /memory/branches</c> — active Git branches with per-branch memory counts.</summary>
public sealed record BranchesResponse
{
    public string RepoIdentifier { get; init; } = "";

    public int SchemaVersion { get; init; }

    public List<BranchInfo> Branches { get; init; } = [];
}

/// <summary>One Git branch with fact/episode counts and trunk/active flags.</summary>
public sealed record BranchInfo
{
    public string GitBranch { get; init; } = "";

    public int FactCount { get; init; }

    public int EpisodeCount { get; init; }

    /// <summary>true for main/master/trunk/default branches.</summary>
    public bool IsTrunk { get; init; }

    /// <summary>true if this is the daemon's active branch.</summary>
    public bool Active { get; init; }
}

/// <summary><c>POST /memory/branch/merge</c> — promote feature-branch memories into trunk.</summary>
public sealed record BranchMergeRequest
{
    /// <summary>Feature branch holding speculative memories.</summary>
    public string SourceBranch { get; init; } = "";

    /// <summary>Target branch (trunk); defaults to "main".</summary>
    public string TargetBranch { get; set; } = "main";

    public string? RepoIdentifier { get; init; }
}

/// <summary><c>POST /pipeline/run</c> — execute one full 4-node macro-FSM pass.</summary>
public sealed record PipelineRunRequest
{
    public string Task { get; init; } = "";

    /// <summary>Client-supplied thread id (server generates one when absent).</summary>
    public string? ThreadId { get; set; }

    public List<string>? Tags { get; init; }

    /// <summary>Declarative updates keyed by category → key → value.</summary>
    public Dictionary<string, Dictionary<string, System.Text.Json.Nodes.JsonNode?>>? DeclarativeUpdates { get; init; }
}

/// <summary><c>/pipeline/run</c> outcome with the full audit trail.</summary>
public sealed record PipelineRunResponse
{
    public string ThreadId { get; init; } = "";

    /// <summary>"completed" | "aborted" | ...</summary>
    public string Status { get; init; } = "";

    public int ContextTokens { get; init; }

    public bool GatekeeperPassed { get; init; }

    public double GatekeeperScore { get; init; }

    public int? ConsolidatedEpisodeId { get; init; }

    public string? FinalArtifact { get; init; }

    public List<System.Text.Json.Nodes.JsonNode>? AuditTrail { get; init; }
}

/// <summary><c>POST /pipeline/intercept</c> — pause an in-flight pipeline thread at its current node.</summary>
public sealed record InterceptRequest
{
    public string ThreadId { get; init; } = "";

    public string? Reason { get; set; }
}

/// <summary><c>POST /pipeline/resume</c> — resume or abort a previously intercepted pipeline thread.</summary>
public sealed record ResumeRequest
{
    public string ThreadId { get; init; } = "";

    /// <summary>"resume" | "abort".</summary>
    public string Action { get; set; } = "resume";
}

/// <summary>Generic acknowledgement from intercept/resume/merge endpoints: {"ok", "action"/"status", ...}.</summary>
public sealed record ActionResponse
{
    public bool Ok { get; init; }

    /// <summary>"intercept" | "resume" | "abort" | endpoint-specific status string.</summary>
    public string? Status { get; init; }

    public string? ThreadId { get; init; }

    /// <summary>Current node when intercepted (e.g. "System1_Gatekeeper").</summary>
    public string? Node { get; init; }

    public string? Error { get; init; }
}
