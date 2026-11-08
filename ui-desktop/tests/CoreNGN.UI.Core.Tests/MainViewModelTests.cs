using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>Covers shell navigation: SelectedTab ↔ SelectedTabIndex mapping and the Ctrl+1..4 NavigateToCommand.</summary>
public class MainViewModelTests
{
    private static MainViewModel CreateVm() => new(new FakeCoreNgnApiClient());

    [Theory]
    [InlineData(MainTab.Tracer, 0)]
    [InlineData(MainTab.MemoryVault, 1)]
    [InlineData(MainTab.RuntimeDoctor, 2)]
    [InlineData(MainTab.Recall, 3)]
    public void SelectedTabIndex_FollowsActiveTab(MainTab tab, int expectedIndex)
    {
        var vm = CreateVm();

        vm.SelectedTab = tab;

        Assert.Equal(expectedIndex, vm.SelectedTabIndex);
    }

    [Theory]
    [InlineData("0", MainTab.Tracer)]
    [InlineData("1", MainTab.MemoryVault)]
    [InlineData("2", MainTab.RuntimeDoctor)]
    [InlineData("3", MainTab.Recall)]
    public void NavigateToCommand_SwitchesTabsByIndex(string parameter, MainTab expected)
    {
        var vm = CreateVm();

        vm.NavigateToCommand.Execute(parameter);

        Assert.Equal(expected, vm.SelectedTab);
    }

    [Theory]
    [InlineData("9")] // out of range.
    [InlineData("-1")]
    [InlineData("abc")]
    [InlineData(null)]
    public void NavigateToCommand_IgnoresInvalidParameters(string? parameter)
    {
        var vm = CreateVm();

        vm.NavigateToCommand.Execute(parameter);

        Assert.Equal(MainTab.Tracer, vm.SelectedTab); // unchanged.
    }

    [Fact]
    public void Ctor_WiresChildViewModelsForKeybindingTargets()
    {
        var vm = CreateVm();

        // Ctrl+P / Delete keybindings target these commands; they must be live from startup.
        Assert.NotNull(vm.MemoryVault.PinCommand);
        Assert.NotNull(vm.MemoryVault.ForgetCommand);
        Assert.NotNull(vm.Tracer.ApproveAndResumeCommand);
    }
}
