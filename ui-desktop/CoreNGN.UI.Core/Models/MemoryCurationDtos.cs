using System.Text.Json.Serialization;

namespace CoreNGN.UI.Core.Models;

/// <summary>A declarative fact row from <c>GET /memory/facts</c>.</summary>
public sealed record MemoryFactDto
{
    public int Id { get; init; }

    public string RepoIdentifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    /// <summary>Taxonomy category (e.g. "user-preferences", "project-conventions").</summary>
    public string Category { get; init; } = "";

    public string Key { get; init; } = "";

    /// <summary>JSON-encoded fact value.</summary>
    public string ValueJson { get; init; } = "";

    public string MemoryType { get; init; } = "FACT";

    public bool Pinned { get; init; }

    public int AccessCount { get; init; }

    public DateTimeOffset? ExpiresAt { get; init; }

    public DateTimeOffset UpdatedAt { get; init; }
}

/// <summary>An episodic artifact row from <c>GET /memory/episodes</c>.</summary>
public sealed record MemoryEpisodeDto
{
    public int Id { get; init; }

    public string RepoIdentifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    public string Task { get; init; } = "";

    public string FinalArtifact { get; init; } = "";

    public List<string> Tags { get; init; } = [];

    /// <summary>Quality score in [0, 1].</summary>
    public double QualityScore { get; init; } = 1.0;

    public bool Pinned { get; init; }

    public DateTimeOffset CreatedAt { get; init; }

    /// <summary>Combined RRF + BM25 + Vector + Recency relevance score.</summary>
    public double HybridScore { get; init; }

    public double RrfScore { get; init; }

    public double Bm25Score { get; init; }

    public double VectorScore { get; init; }

    /// <summary>Temporal decay multiplier in (0, 1].</summary>
    public double RecencyDecay { get; init; } = 1.0;
}

/// <summary><c>POST /memory/pin</c> — pin (or unpin) a declarative fact as immutable.</summary>
public sealed record PinRequest
{
    public string Category { get; init; } = "";

    public string Key { get; init; } = "";

    /// <summary>true to pin, false to unpin.</summary>
    public bool Pinned { get; set; } = true;

    public string? GitBranch { get; init; }
}

/// <summary><c>POST /memory/forget</c> — atomically purge a fact or episode. Target: "fact:&lt;id&gt;" | "ep:&lt;id&gt;" | "&lt;n&gt;" | "category:key".</summary>
public sealed record ForgetRequest
{
    public string Target { get; init; } = "";

    /// <summary>Bypass pin protection.</summary>
    public bool Force { get; set; }
}

/// <summary><c>POST /memory/prune</c> — batch garbage-collect outdated / low-salience memories.</summary>
public sealed record PruneRequest
{
    public int OlderThanDays { get; set; } = 30;

    /// <summary>Minimum salience score in [0, 1]; records below are pruned.</summary>
    public double MinSalienceScore { get; set; } = 0.5;

    public bool DryRun { get; set; }
}

/// <summary><c>POST /memory/explain</c> — request payload for hybrid retrieval explanation.</summary>
public sealed record ExplainRequest
{
    public string Query { get; init; } = "";

    [JsonPropertyName("top_k")]
    public int TopK { get; init; } = 8;
}

/// <summary><c>GET|POST /memory/explain</c> — hybrid retrieval explanation report.</summary>
public sealed record ExplainResponse
{
    public string Query { get; init; } = "";

    public string ActiveGitBranch { get; init; } = "";

    public string RepoIdentifier { get; init; } = "";

    public int MaxTokenBudget { get; init; } = 799;

    public int TotalTokensUsed { get; init; }

    public double Bm25Weight { get; init; }

    public double VectorWeight { get; init; }

    public List<ExplainCandidate> Candidates { get; init; } = [];
}

/// <summary>Granular score and token-budget breakdown for one retrieval candidate.</summary>
public sealed record ExplainCandidate
{
    public int Rank { get; init; }

    /// <summary>"repo_truth" | "declarative" | "episodic".</summary>
    public string Tier { get; init; } = "";

    public string Identifier { get; init; } = "";

    public string GitBranch { get; init; } = "";

    public bool Pinned { get; init; }

    public double RrfScore { get; init; }

    public double Bm25RawNormalized { get; init; }

    public double Bm25Weighted { get; init; }

    public double VectorCosine { get; init; }

    public double VectorWeighted { get; init; }

    public double QualityScore { get; init; } = 1.0;

    public double RecencyDecay { get; init; } = 1.0;

    public double BranchMultiplier { get; init; } = 1.0;

    public double FinalHybridScore { get; init; }

    public int EstimatedTokenCost { get; init; }

    public int CumulativeTokensIfIncluded { get; init; }

    public bool IncludedInBudget { get; init; } = true;

    public string Justification { get; init; } = "";
}
