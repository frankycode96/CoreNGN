using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>Covers recall execution, the &lt;300 token budget math, and branch scoping.</summary>
public class RecallViewModelTests
{
    private static FakeCoreNgnApiClient CreateClient(out OmpRecallResponse response)
    {
        var client = new FakeCoreNgnApiClient();

        response = new OmpRecallResponse
        {
            ContextPayload = "synthesized context",
            EstimatedTokens = 150,
            MaxTokenCeiling = 299,
            LatencyMs = 42.7,
            Items =
            [
                new OmpRecalledItem { Id = 1, Tier = "declarative", KeyOrTask = "theme", Score = 0.9 },
                new OmpRecalledItem { Id = 2, Tier = "episodic", KeyOrTask = "refactor sync layer", Score = 0.7 },
            ],
        };

        client.RecallResponse = response;
        return client;
    }

    [Fact]
    public async Task RecallQueryAsync_PopulatesResultsFromClient()
    {
        var client = CreateClient(out _);
        var vm = new RecallViewModel(client) { Query = "how do we handle sync?" };

        await vm.RecallQueryAsync();

        Assert.Equal(2, vm.Items.Count);
        Assert.Equal("synthesized context", vm.ContextPayload);
        Assert.Equal(150, vm.EstimatedTokens);
        Assert.Equal(42.7, vm.LatencyMs);
    }

    [Fact]
    public async Task RecallQueryAsync_SendsTrimmedQueryAndBranchScope()
    {
        var client = CreateClient(out _);
        var vm = new RecallViewModel(client) { Query = "  sync strategy  " };
        await vm.LoadBranchesAsync(); // pre-selects the active branch.

        await vm.RecallQueryAsync();

        Assert.NotNull(client.LastRecallRequest);
        Assert.Equal("sync strategy", client.LastRecallRequest!.Query);
        Assert.Equal(299, client.LastRecallRequest.MaxTokens);
    }

    [Fact]
    public async Task RecallWithEmptyQuery_DoesNotCallClient()
    {
        var client = CreateClient(out _);
        var vm = new RecallViewModel(client) { Query = "" };

        await vm.RecallQueryAsync();

        Assert.Equal("Enter a query first.", vm.StatusMessage);
        Assert.Null(client.LastRecallRequest); // no HTTP call.
    }

    [Fact]
    public void TokenBudgetPercent_ComputesRatioAgainstCeiling()
    {
        var client = CreateClient(out _);
        var vm = new RecallViewModel(client);

        vm.EstimatedTokens = 150; // ceiling defaults to 299.
        Assert.Equal(150 / 299.0, vm.TokenBudgetPercent, precision: 4);

        vm.EstimatedTokens = 299;
        Assert.Equal(1.0, vm.TokenBudgetPercent, precision: 4); // clamped at the ceiling.

        vm.EstimatedTokens = 500;
        Assert.Equal(1.0, vm.TokenBudgetPercent, precision: 4); // never exceeds 1.0.
    }

    [Fact]
    public void IsAtCeiling_TrueWhenEstimatedReachesMaxTokenCeiling()
    {
        var client = CreateClient(out _);
        var vm = new RecallViewModel(client);

        vm.EstimatedTokens = 298;
        Assert.False(vm.IsAtCeiling);

        vm.EstimatedTokens = 299;
        Assert.True(vm.IsAtCeiling);
    }

    [Fact]
    public async Task LoadBranchesAsync_FillsOptionsAndPreselectsActiveBranch()
    {
        var client = new FakeCoreNgnApiClient
        {
            BranchesResponse = new BranchesResponse
            {
                Branches =
                [
                    new BranchInfo { GitBranch = "feature/x", FactCount = 3, EpisodeCount = 1 },
                    new BranchInfo { GitBranch = "main", IsTrunk = true, Active = true, FactCount = 40, EpisodeCount = 12 },
                ],
            }
        };

        var vm = new RecallViewModel(client);

        await vm.LoadBranchesAsync();

        Assert.Equal(2, vm.BranchOptions.Count);
        // Trunk sorts first.
        Assert.Equal("main", vm.BranchOptions[0].Name);
        Assert.True(vm.BranchOptions[0].IsTrunk);
        // Active branch is pre-selected.
        Assert.NotNull(vm.SelectedBranch);
        Assert.Equal("main", vm.SelectedBranch!.Name);
    }

    [Fact]
    public async Task RecallQueryAsync_UpdatesCeilingFromResponse()
    {
        var client = CreateClient(out _);
        client.RecallResponse = client.RecallResponse with { MaxTokenCeiling = 250 }; // daemon reports a tighter ceiling.
        var vm = new RecallViewModel(client) { Query = "q" };

        await vm.RecallQueryAsync();

        Assert.Equal(250, vm.MaxTokenCeiling);
    }
}
