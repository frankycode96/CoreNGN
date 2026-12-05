using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>Covers load / pin-toggle / forget / two-step prune confirmation commands against the in-memory fake client.</summary>
public class MemoryVaultViewModelTests
{
    private static FakeCoreNgnApiClient CreateClient(out List<MemoryFactDto> facts, out List<MemoryEpisodeDto> episodes)
    {
        var client = new FakeCoreNgnApiClient();

        facts =
        [
            new MemoryFactDto { Id = 1, Category = "user-preferences", Key = "theme", Pinned = false },
            new MemoryFactDto { Id = 2, Category = "project-conventions", Key = "style", Pinned = true },
        ];

        episodes =
        [
            new MemoryEpisodeDto { Id = 10, Task = "refactor sync layer", QualityScore = 0.9 },
            new MemoryEpisodeDto { Id = 11, Task = "abandoned spike", QualityScore = 0.2 },
        ];

        client.Facts.AddRange(facts);
        client.Episodes.AddRange(episodes);
        return client;
    }

    [Fact]
    public async Task LoadAsync_PopulatesFactsAndEpisodes()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);

        await vm.LoadAsync();

        Assert.Equal(2, vm.Facts.Count);
        Assert.Equal(2, vm.Episodes.Count);
        Assert.False(vm.IsEmpty);
        Assert.Equal("Loaded 2 facts + 2 episodes.", vm.StatusMessage);
    }

    [Fact]
    public async Task LoadAsync_RespectsCategoryFilter()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client) { CategoryFilter = "user-preferences" };

        await vm.LoadAsync();

        Assert.Single(vm.Facts);
        Assert.Equal("theme", vm.Facts[0].Key);
    }

    [Fact]
    public async Task PinSelectedFact_TogglesPinnedAndReloads()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);
        await vm.LoadAsync();

        vm.SelectedFact = vm.Facts.Single(f => f.Key == "theme");
        await vm.PinSelectedFactAsync();

        Assert.NotNull(client.LastPinRequest);
        Assert.True(client.LastPinRequest!.Pinned);
        Assert.Equal("user-preferences", client.LastPinRequest.Category);
        Assert.Equal("theme", client.LastPinRequest.Key);

        Assert.True(vm.Facts.Single(f => f.Key == "theme").Pinned);
    }

    [Fact]
    public async Task PinSelectedFact_UnpinsAlreadyPinnedFact()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);
        await vm.LoadAsync();

        vm.SelectedFact = vm.Facts.Single(f => f.Key == "style");
        await vm.PinSelectedFactAsync();

        Assert.False(client.LastPinRequest!.Pinned);
    }

    [Fact]
    public async Task PinWithoutSelection_ReportsStatus()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);

        await vm.PinSelectedFactAsync();

        Assert.Equal("Select a fact to pin.", vm.StatusMessage);
        Assert.Null(client.LastPinRequest);
    }

    [Fact]
    public async Task Forget_FirstPress_ArmsConfirmationWithoutRequest()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);
        await vm.LoadAsync();

        vm.SelectedFact = vm.Facts.Single(f => f.Id == 1);
        await vm.ForgetSelectedAsync();

        Assert.Null(client.LastForgetTarget);
        Assert.Equal("fact:1", vm.ForgetArmedTarget);
        Assert.Equal("Press Delete again to forget 'fact:1'.", vm.StatusMessage);
    }

    [Fact]
    public async Task ForgetSelectedFact_BuildsFactTarget()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);
        await vm.LoadAsync();

        vm.SelectedFact = vm.Facts.Single(f => f.Id == 1);
        await vm.ForgetSelectedAsync(); // arm
        await vm.ForgetSelectedAsync(); // confirm

        Assert.Equal("fact:1", client.LastForgetTarget);
        Assert.Null(vm.ForgetArmedTarget);
        Assert.DoesNotContain(vm.Facts, f => f.Id == 1);
    }

    [Fact]
    public async Task ForgetSelectedEpisode_BuildsEpTarget()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client);
        await vm.LoadAsync();

        vm.SelectedEpisode = vm.Episodes.Single(e => e.Id == 10);
        await vm.ForgetSelectedAsync(); // arm
        await vm.ForgetSelectedAsync(); // confirm

        Assert.Equal("ep:10", client.LastForgetTarget);
    }

    [Fact]
    public async Task Prune_FirstCallRunsDryRunAndArmsConfirmation_SecondCallExecutesDestructivePrune()
    {
        var client = CreateClient(out _, out _);
        var vm = new CurationViewModel(client);
        await vm.LoadAsync();

        // Step 1: First PruneAsync runs DryRun=true and sets IsPruneConfirmPending=true
        await vm.PruneAsync();

        Assert.Single(client.PruneRequests);
        Assert.True(client.PruneRequests[0].DryRun);
        Assert.True(vm.IsPruneConfirmPending);
        Assert.Contains(vm.Episodes, e => e.Id == 11); // not deleted yet

        // Step 2: Second PruneAsync confirms and executes DryRun=false
        await vm.PruneAsync();

        Assert.Equal(2, client.PruneRequests.Count);
        Assert.True(client.PruneRequests[0].DryRun);
        Assert.False(client.PruneRequests[1].DryRun);
        Assert.False(vm.IsPruneConfirmPending);
        Assert.All(client.PruneRequests, r => Assert.Equal((30, 0.5), (r.OlderThanDays, r.MinSalienceScore)));
        Assert.DoesNotContain(vm.Episodes, e => e.Id == 11);
    }

    [Fact]
    public async Task Prune_CancelPruneConfirmation_DisarmsWithoutExecutingDestructivePrune()
    {
        var client = CreateClient(out _, out _);
        var vm = new CurationViewModel(client);

        await vm.PruneAsync();
        Assert.True(vm.IsPruneConfirmPending);

        vm.CancelPruneCommand.Execute(null);

        Assert.False(vm.IsPruneConfirmPending);
        Assert.Single(client.PruneRequests);
        Assert.True(client.PruneRequests[0].DryRun);
    }

    // ------------------------------------------------------------------
    // Phase D: Explain Breakdown panel
    // ------------------------------------------------------------------

    [Fact]
    public async Task RunExplainCommand_FetchesReportAndReportsStatus()
    {
        var client = CreateClient(out _, out _);
        client.ExplainResponse = new ExplainResponse
        {
            Query = "sync layer",
            ActiveGitBranch = "main",
            MaxTokenBudget = 800,
            TotalTokensUsed = 640,
            Candidates =
            [
                new ExplainCandidate { Rank = 1, Tier = "declarative", Identifier = "project-conventions:style", Bm25Weighted = 0.3, VectorWeighted = 0.1, RrfScore = 0.016, RecencyDecay = 0.9, FinalHybridScore = 0.42, EstimatedTokenCost = 120, IncludedInBudget = true },
                new ExplainCandidate { Rank = 2, Tier = "episodic", Identifier = "ep:10", Bm25Weighted = 0.1, VectorWeighted = 0.3, RrfScore = 0.014, RecencyDecay = 0.8, FinalHybridScore = 0.31, EstimatedTokenCost = 900, IncludedInBudget = false },
            ],
        };

        var vm = new MemoryVaultViewModel(client) { ExplainQuery = "sync layer" };
        await vm.RunExplainCommand.ExecuteAsync(null);

        Assert.Equal("sync layer", client.LastExplainQuery);
        Assert.NotNull(vm.ExplainReport);
        Assert.Equal(2, vm.ExplainReport!.Candidates.Count);
        Assert.Equal("Explained 'sync layer': 2 candidates, 640/800 tokens.", vm.StatusMessage);
    }

    [Fact]
    public async Task RunExplainCommand_WithoutQuery_ReportsStatus()
    {
        var client = CreateClient(out _, out _);
        var vm = new MemoryVaultViewModel(client) { ExplainQuery = "  " };

        await vm.RunExplainCommand.ExecuteAsync(null);

        Assert.Equal("Enter a query to explain.", vm.StatusMessage);
        Assert.Null(vm.ExplainReport);
    }

    [Fact]
    public void Bm25Share_SplitsCombinedSignal()
    {
        var c = new ExplainCandidate { Bm25Weighted = 0.3, VectorWeighted = 0.1 };

        Assert.Equal(0.75, MemoryVaultViewModel.Bm25Share(c), precision: 4);
    }

    [Fact]
    public void Bm25Share_ZeroWhenNoSignal()
    {
        var c = new ExplainCandidate();

        Assert.Equal(0, MemoryVaultViewModel.Bm25Share(c));
        Assert.Equal(0, MemoryVaultViewModel.VectorShare(c));
    }

    [Fact]
    public void VectorShare_SplitsCombinedSignal()
    {
        var c = new ExplainCandidate { Bm25Weighted = 0.1, VectorWeighted = 0.3 };

        Assert.Equal(0.75, MemoryVaultViewModel.VectorShare(c), precision: 4);
    }

    [Fact]
    public void TokenHeadroom_ComputesRemainingBudget()
    {
        var report = new ExplainResponse { MaxTokenBudget = 800, TotalTokensUsed = 640 };

        Assert.Equal(160, MemoryVaultViewModel.TokenHeadroom(report));
    }

    [Fact]
    public void TokenHeadroom_ClampsToZeroWhenOverBudget()
    {
        var report = new ExplainResponse { MaxTokenBudget = 800, TotalTokensUsed = 950 };

        Assert.Equal(0, MemoryVaultViewModel.TokenHeadroom(report));
    }
}
