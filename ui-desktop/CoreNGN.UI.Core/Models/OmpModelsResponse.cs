namespace CoreNGN.UI.Core.Models;

/// <summary><c>GET /models</c> — OMP Mental Model registry + active runtime configuration.</summary>
public sealed record OmpModelsResponse
{
    public List<OmpModelInfo> MentalModels { get; init; } = [];

    /// <summary>System-1 runtime configuration (arbitrary JSON object).</summary>
    public System.Text.Json.Nodes.JsonNode? System1Runtime { get; init; }

    /// <summary>System-2 runtime configuration (arbitrary JSON object).</summary>
    public System.Text.Json.Nodes.JsonNode? System2Runtime { get; init; }
}

/// <summary>Descriptor for one OMP Mental Model or System-1/System-2 runtime component.</summary>
public sealed record OmpModelInfo
{
    public string Name { get; init; } = "";

    public string Description { get; init; } = "";

    /// <summary>"mental-model" | "system-1-runtime" | "system-2-runtime".</summary>
    public string Kind { get; init; } = "mental-model";

    public System.Text.Json.Nodes.JsonNode? Config { get; init; }
}
