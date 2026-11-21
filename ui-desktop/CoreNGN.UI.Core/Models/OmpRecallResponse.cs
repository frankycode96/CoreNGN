namespace CoreNGN.UI.Core.Models;

/// <summary><c>GET|POST /recall</c> — hybrid memory retrieval with a strict &lt;300 token ceiling.</summary>
public sealed record OmpRecallRequest
{
    /// <summary>The recall query (maps to <c>?q=</c>).</summary>
    public string Query { get; init; } = "";

    public string? RepoIdentifier { get; init; }

    public string? GitBranch { get; init; }

    /// <summary>"user-preferences" | "project-conventions" | "project-decisions".</summary>
    public string? MentalModel { get; init; }

    /// <summary>Token ceiling for the synthesized context payload (server enforces &le;299).</summary>
    public int MaxTokens { get; init; } = 299;

    public int Limit { get; init; } = 10;
}

/// <summary><c>/recall</c> response with synthesized context payload and per-model items.</summary>
public sealed record OmpRecallResponse
{
    public string Query { get; init; } = "";

    public string RepoIdentifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    /// <summary>Branches visible from the requested scope (trunk inheritance).</summary>
    public List<string> VisibleBranches { get; init; } = [];

    /// <summary>Synthesized context payload ready for prompt injection.</summary>
    public string ContextPayload { get; init; } = "";

    /// <summary>Estimated tokens of <see cref="ContextPayload"/> (strictly &lt;300).</summary>
    public int EstimatedTokens { get; init; }

    public int MaxTokenCeiling { get; init; } = 299;

    /// <summary>Items grouped by mental model ("user-preferences", "project-conventions", ...).</summary>
    public Dictionary<string, List<OmpRecalledItem>> MentalModels { get; init; } = new();

    /// <summary>Flat list of all recalled items.</summary>
    public List<OmpRecalledItem> Items { get; init; } = [];

    /// <summary>Optional Code Graph symbols linked to recalled memories.</summary>
    public List<GraphNodeDto> CodeContext { get; init; } = [];

    public bool Truncated { get; init; }

    public double LatencyMs { get; init; }
}

/// <summary>A single recalled memory record mapped onto the OMP Mental Model taxonomy.</summary>
public sealed record OmpRecalledItem
{
    public int Id { get; init; }

    /// <summary>"declarative" | "episodic".</summary>
    public string Tier { get; init; } = "";

    public string MentalModel { get; init; } = "";

    public string RepoIdentifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    /// <summary>Fact key (declarative) or task description (episodic).</summary>
    public string KeyOrTask { get; init; } = "";

    public string Content { get; init; } = "";

    public bool Pinned { get; init; }

    public double Score { get; init; }

    public double Bm25Score { get; init; }

    public double VectorScore { get; init; }

    /// <summary>Normalized Reciprocal Rank Fusion (k=60) score in [0, 1].</summary>
    public double RrfScore { get; init; }

    /// <summary>Temporal decay multiplier in (0, 1].</summary>
    public double RecencyDecay { get; init; } = 1.0;

    public int TokenEstimate { get; init; }
}
