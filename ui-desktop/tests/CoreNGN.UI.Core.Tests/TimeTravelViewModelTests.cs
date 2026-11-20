using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>
/// Unit tests for <see cref="TimeTravelViewModel"/>: fetching real branch/episode history snapshots,
/// inspecting historical state, filtering by branch, promoting feature branches to trunk,
/// and intercepting/resuming/aborting active threads.
/// </summary>
public class TimeTravelViewModelTests
{
    private static FakeCoreNgnApiClient CreateSeededClient()
    {
        var client = new FakeCoreNgnApiClient
        {
            BranchesResponse = new BranchesResponse
            {
                RepoIdentifier = "corengn",
                SchemaVersion = 3,
                Branches =
                [
                    new BranchInfo { GitBranch = "feature/time-travel", FactCount = 1, EpisodeCount = 1, IsTrunk = false, Active = true },
                    new BranchInfo { GitBranch = "main", FactCount = 2, EpisodeCount = 1, IsTrunk = true, Active = false },
                ]
            }
        };

        client.Episodes.AddRange(
        [
            new MemoryEpisodeDto
            {
                Id = 101,
                RepoIdentifier = "corengn",
                GitBranch = "main",
                Task = "bootstrap wal pool",
                FinalArtifact = "class ConnectionPool: ...",
                QualityScore = 0.94
            },
            new MemoryEpisodeDto
            {
                Id = 102,
                RepoIdentifier = "corengn",
                GitBranch = "feature/time-travel",
                Task = "add snapshot inspector",
                FinalArtifact = "public partial class TimeTravelViewModel ...",
                QualityScore = 0.89
            }
        ]);

        client.Facts.AddRange(
        [
            new MemoryFactDto { Id = 1, GitBranch = "main", Category = "project-conventions", Key = "wal", ValueJson = "\"enabled\"", Pinned = true },
            new MemoryFactDto { Id = 2, GitBranch = "feature/time-travel", Category = "project-decisions", Key = "inspector", ValueJson = "\"avalonia\"", Pinned = false },
        ]);

        return client;
    }

    [Fact]
    public async Task LoadSnapshotsAsync_PopulatesBranchesSnapshotsAndSelectsActiveSnapshot()
    {
        var client = CreateSeededClient();
        var vm = new TimeTravelViewModel(client);

        await vm.LoadSnapshotsAsync();

        Assert.False(vm.IsEmpty);
        Assert.Equal(2, vm.Branches.Count);
        Assert.Equal("main", vm.Branches[0].GitBranch); // trunk ordered first
        Assert.NotNull(vm.SelectedBranch);
        Assert.Equal("feature/time-travel", vm.SelectedBranch!.GitBranch); // active branch selected

        Assert.Single(vm.Snapshots);
        Assert.Equal(102, vm.Snapshots[0].Id);
        Assert.Equal("add snapshot inspector", vm.InspectedTask);
        Assert.Contains("TimeTravelViewModel", vm.InspectedArtifact);
    }

    [Fact]
    public async Task SelectingDifferentBranch_FiltersSnapshotsAndInspectsFirstEpisode()
    {
        var client = CreateSeededClient();
        var vm = new TimeTravelViewModel(client);
        await vm.LoadSnapshotsAsync();

        vm.SelectedBranch = vm.Branches.Single(b => b.GitBranch == "main");

        Assert.Single(vm.Snapshots);
        Assert.Equal(101, vm.Snapshots[0].Id);
        Assert.Equal("bootstrap wal pool", vm.InspectedTask);
        Assert.Equal(0.94, vm.InspectedQualityScore, precision: 2);
    }

    [Fact]
    public async Task MergeSelectedBranchAsync_SendsBranchMergeRequestAndRefreshes()
    {
        var client = CreateSeededClient();
        var vm = new TimeTravelViewModel(client);
        await vm.LoadSnapshotsAsync();

        vm.SelectedBranch = vm.Branches.Single(b => b.GitBranch == "feature/time-travel");
        vm.TargetMergeBranch = "main";

        await vm.MergeBranchCommand.ExecuteAsync(null);

        Assert.NotNull(client.LastMergeRequest);
        Assert.Equal("feature/time-travel", client.LastMergeRequest!.SourceBranch);
        Assert.Equal("main", client.LastMergeRequest.TargetBranch);
    }

    [Fact]
    public async Task ThreadControlCommands_SendInterceptResumeAndAbortRequests()
    {
        var client = CreateSeededClient();
        var vm = new TimeTravelViewModel(client) { ActiveThreadId = "thread-tt-7" };

        await vm.InterceptCommand.ExecuteAsync(null);
        Assert.NotNull(client.LastInterceptRequest);
        Assert.Equal("thread-tt-7", client.LastInterceptRequest!.ThreadId);

        await vm.ResumeCommand.ExecuteAsync(null);
        Assert.NotNull(client.LastResumeRequest);
        Assert.Equal("thread-tt-7", client.LastResumeRequest!.ThreadId);
        Assert.Equal("resume", client.LastResumeRequest.Action);

        await vm.AbortCommand.ExecuteAsync(null);
        Assert.Equal("abort", client.LastResumeRequest.Action);
    }
}
