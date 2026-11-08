namespace CoreNGN.UI.Core.Models;

/// <summary><c>GET /health</c> — zero-VRAM daemon health probe with WAL verification.</summary>
public sealed record HealthResponse
{
    /// <summary>"ok" | "degraded" | "unhealthy".</summary>
    public string Status { get; init; } = "";

    public string Version { get; init; } = "";

    public double UptimeSeconds { get; init; }

    public int FsmMachinesLoaded { get; init; }

    public int ActiveSessions { get; init; }

    public DateTimeOffset? CheckedAt { get; init; }

    /// <summary>SQLite journal mode verification ("WAL").</summary>
    public string? WalStatus { get; init; }

    /// <summary>Zero-VRAM invariant: always 0 on this daemon.</summary>
    public long VramBytesUsed { get; init; }
}
