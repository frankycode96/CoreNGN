namespace CoreNGN.UI.Core.Models;

public sealed record ProjectDto
{
    public string Id { get; init; } = "";
    public string Name { get; init; } = "";
    public string Root { get; init; } = "";
    public bool Available { get; init; }
    public string GraphState { get; init; } = "";

    public string DisplayName => $"{Name} — {Root}";
    public string AvailabilityLabel => Available ? "Folder available" : "Folder unavailable";
    public string GraphStateLabel => GraphState switch
    {
        "indexed" => "Code indexed",
        "unindexed" => "Code not indexed",
        "stale" => "Index needs updating",
        _ => "Index status unknown",
    };
}

public sealed record RegisterProjectRequest(string Name, string Root);
public sealed record MoveProjectRequest(string Root);
