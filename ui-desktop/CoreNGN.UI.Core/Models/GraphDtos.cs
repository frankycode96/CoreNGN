using System.Text.Json.Serialization;

namespace CoreNGN.UI.Core.Models;

/// <summary>Indexed repository summary returned by <c>GET /graph/status</c>.</summary>
public sealed record GraphRepoSummaryDto
{
    public string Scope { get; init; } = "";
    public string Root { get; init; } = "";
    public string Branch { get; init; } = "";
    public string? IndexedAt { get; init; }
    public int FilesCount { get; init; }
    public int NodesCount { get; init; }
    public int EdgesCount { get; init; }

    public string DisplayName => string.IsNullOrWhiteSpace(Root) ? Scope : $"{System.IO.Path.GetFileName(Root.TrimEnd('/', '\\'))} ({NodesCount} nodes)";
}

/// <summary>Indexing job status record from <c>GET /graph/status</c>.</summary>
public sealed record GraphJobDto
{
    public string JobId { get; init; } = "";
    public string Scope { get; init; } = "";
    public string RepoPath { get; init; } = "";
    public string Branch { get; init; } = "";
    public string Status { get; init; } = "";
    public string CreatedAt { get; init; } = "";
    public string? StartedAt { get; init; }
    public string? FinishedAt { get; init; }
    public string? Error { get; init; }
}

/// <summary>Response for <c>GET /graph/status</c>.</summary>
public sealed record GraphStatusResponse
{
    public List<GraphRepoSummaryDto> Repos { get; init; } = [];
    public GraphJobDto? ActiveJob { get; init; }
    public List<GraphJobDto> RecentJobs { get; init; } = [];
    public List<string> Allowlist { get; init; } = [];
}

/// <summary>Request body for <c>POST /graph/index</c>.</summary>
public sealed record GraphIndexRequest
{
    public string RepoPath { get; init; } = "";
    public bool Force { get; init; }
}

/// <summary>Response for <c>POST /graph/index</c> (202 Accepted).</summary>
public sealed record GraphIndexResponse
{
    public string JobId { get; init; } = "";
    public string Scope { get; init; } = "";
    public string RepoPath { get; init; } = "";
    public string Status { get; init; } = "";
}

/// <summary>Single symbol/module/entity node in the CoreNGN Code Graph.</summary>
public sealed record GraphNodeDto
{
    public string NodeId { get; init; } = "";
    public string Label { get; init; } = "";
    public string Kind { get; init; } = "";
    public string? SourceKey { get; init; }
    public string? Location { get; init; }
    public int? Hop { get; init; }
}

/// <summary>Directed relationship edge between two graph nodes.</summary>
public sealed record GraphEdgeDto
{
    public string Src { get; init; } = "";
    public string Dst { get; init; } = "";
    public string Relation { get; init; } = "";
    public string Confidence { get; init; } = "EXTRACTED";
    public double Weight { get; init; } = 1.0;
    public string? SourceKey { get; init; }
    public string? Direction { get; init; }
}

/// <summary>Response for <c>GET /graph/search</c>.</summary>
public sealed record GraphSearchResponse
{
    public string Scope { get; init; } = "";
    public string Query { get; init; } = "";
    public List<GraphNodeDto> Nodes { get; init; } = [];
}

/// <summary>Response for <c>GET /graph/neighbors</c>.</summary>
public sealed record GraphNeighborsResponse
{
    public string Scope { get; init; } = "";
    public GraphNodeDto? Node { get; init; }
    public List<GraphNodeDto> Nodes { get; init; } = [];
    public List<GraphEdgeDto> Edges { get; init; } = [];
}

/// <summary>Response for <c>GET /graph/path</c>.</summary>
public sealed record GraphPathResponse
{
    public string Scope { get; init; } = "";
    public bool Found { get; init; }
    public string Src { get; init; } = "";
    public string Dst { get; init; } = "";
    public int Depth { get; init; }
    public List<GraphNodeDto> Nodes { get; init; } = [];
    public List<GraphEdgeDto> Edges { get; init; } = [];
}

/// <summary>One reverse-dependent symbol affected by changing a target node.</summary>
public sealed record GraphImpactItemDto
{
    public GraphNodeDto Node { get; init; } = new();
    public int Depth { get; init; }
    public string ViaRelation { get; init; } = "";
    public string ViaNode { get; init; } = "";
}

/// <summary>Response for <c>GET /graph/impact</c>.</summary>
public sealed record GraphImpactResponse
{
    public string Scope { get; init; } = "";
    public GraphNodeDto? Target { get; init; }
    public List<GraphImpactItemDto> Items { get; init; } = [];
    public int Total { get; init; }
}

/// <summary>Response for <c>GET /graph/context</c>.</summary>
public sealed record GraphContextResponse
{
    public string Scope { get; init; } = "";
    public string Query { get; init; } = "";
    public string Text { get; init; } = "";
    public int CharCount { get; init; }
    public List<GraphNodeDto> Nodes { get; init; } = [];
    public List<GraphEdgeDto> Edges { get; init; } = [];
}

/// <summary>Request body for <c>POST /graph/export-html</c>.</summary>
public sealed record GraphExportHtmlRequest
{
    public string? Repo { get; init; }
}

/// <summary>Response for <c>POST /graph/export-html</c>.</summary>
public sealed record GraphExportHtmlResponse
{
    public string Scope { get; init; } = "";
    public string Path { get; init; } = "";
    public int NodesCount { get; init; }
    public int EdgesCount { get; init; }
}

/// <summary>Response for <c>DELETE /graph/repo</c>.</summary>
public sealed record GraphDeleteResponse
{
    public bool Deleted { get; init; }
    public string Scope { get; init; } = "";
    public bool CachePurged { get; init; }
}

/// <summary>Response for <c>POST /graph/purge</c>.</summary>
public sealed record GraphPurgeResponse
{
    public int DeletedRepos { get; init; }
    public List<string> Scopes { get; init; } = [];
    public bool CachePurged { get; init; }
}
