using System.Text.Json.Serialization;

namespace CoreNGN.UI.Core.Models;

/// <summary>
/// Source-generated JSON serializer context for every daemon DTO.
/// Snake-case property naming + ISO-8601 date handling + flexible number parsing, matching the FastAPI/Pydantic contract.
/// Usage: <c>JsonSerializer.Serialize(obj, CoreNgnJsonContext.Default.OmpRecallResponse)</c>.
/// </summary>
[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower,
    NumberHandling = JsonNumberHandling.AllowReadingFromString)]
[JsonSerializable(typeof(HealthResponse))]
[JsonSerializable(typeof(OmpModelsResponse))]
[JsonSerializable(typeof(OmpModelInfo))]
[JsonSerializable(typeof(List<OmpModelInfo>))]
[JsonSerializable(typeof(OmpRecallRequest))]
[JsonSerializable(typeof(OmpRecallResponse))]
[JsonSerializable(typeof(OmpRecalledItem))]
[JsonSerializable(typeof(List<OmpRecalledItem>))]
[JsonSerializable(typeof(Dictionary<string, List<OmpRecalledItem>>))]
[JsonSerializable(typeof(OmpRetainRequest))]
[JsonSerializable(typeof(OmpConversationTurn))]
[JsonSerializable(typeof(List<OmpConversationTurn>))]
[JsonSerializable(typeof(OmpRetainResponse))]
[JsonSerializable(typeof(TracerEvent))]
[JsonSerializable(typeof(List<TracerEvent>))]
[JsonSerializable(typeof(SubWorkerRoundPayloadDto))]
[JsonSerializable(typeof(TelemetryMetrics))]
[JsonSerializable(typeof(TelemetryStreamFrame))]
[JsonSerializable(typeof(MemoryFactDto))]
[JsonSerializable(typeof(List<MemoryFactDto>))]
[JsonSerializable(typeof(MemoryEpisodeDto))]
[JsonSerializable(typeof(List<MemoryEpisodeDto>))]
[JsonSerializable(typeof(PinRequest))]
[JsonSerializable(typeof(ForgetRequest))]
[JsonSerializable(typeof(PruneRequest))]
[JsonSerializable(typeof(ExplainRequest))]
[JsonSerializable(typeof(ExplainResponse))]
[JsonSerializable(typeof(ExplainCandidate))]
[JsonSerializable(typeof(List<ExplainCandidate>))]
[JsonSerializable(typeof(BranchesResponse))]
[JsonSerializable(typeof(BranchInfo))]
[JsonSerializable(typeof(List<BranchInfo>))]
[JsonSerializable(typeof(ActionResponse))]
[JsonSerializable(typeof(BranchMergeRequest))]
[JsonSerializable(typeof(PipelineRunRequest))]
[JsonSerializable(typeof(PipelineRunResponse))]
[JsonSerializable(typeof(InterceptRequest))]
[JsonSerializable(typeof(ResumeRequest))]
[JsonSerializable(typeof(WsCommand))]
[JsonSerializable(typeof(WelcomeFrame))]
public partial class CoreNgnJsonContext : JsonSerializerContext { }
