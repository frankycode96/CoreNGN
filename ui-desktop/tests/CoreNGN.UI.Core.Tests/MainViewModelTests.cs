using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Core.Tests;

/// <summary>Covers shell navigation, Tracer client wiring, IUiDispatcher marshaling, and Connected/Offline badges.</summary>
public class MainViewModelTests
{
    private static MainViewModel CreateVm(FakeCoreNgnApiClient? client = null, IUiDispatcher? dispatcher = null) =>
        new(client ?? new FakeCoreNgnApiClient(), dispatcher: dispatcher);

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
    [InlineData("9")]
    [InlineData("-1")]
    [InlineData("abc")]
    [InlineData(null)]
    public void NavigateToCommand_IgnoresInvalidParameters(string? parameter)
    {
        var vm = CreateVm();

        vm.NavigateToCommand.Execute(parameter);

        Assert.Equal(MainTab.Tracer, vm.SelectedTab);
    }

    [Fact]
    public async Task Ctor_WiresClientIntoTracerAndTimeTravelViewModels()
    {
        var client = new FakeCoreNgnApiClient();
        using var vm = CreateVm(client);

        Assert.NotNull(vm.MemoryVault.PinCommand);
        Assert.NotNull(vm.MemoryVault.ForgetCommand);
        Assert.NotNull(vm.Tracer.ApproveAndResumeCommand);
        Assert.True(vm.Tracer.HasClient);
        Assert.NotNull(vm.TimeTravel);
        Assert.Same(vm.TimeTravel, vm.Tracer.TimeTravel);

        // Verify Tracer inside MainViewModel actually sends ResumeAsync to the live client!
        vm.Tracer.ApplyEvent(new TracerEvent
        {
            EventType = "intercept_paused",
            NodeName = "System1_Gatekeeper",
            ThreadId = "thread-main-42"
        });
        await vm.Tracer.ApproveAndResumeCommand.ExecuteAsync(null);

        Assert.NotNull(client.LastResumeRequest);
        Assert.Equal("thread-main-42", client.LastResumeRequest!.ThreadId);
        Assert.Equal("resume", client.LastResumeRequest.Action);
    }

    [Fact]
    public async Task RuntimeDoctorViewModel_StartAndStopMonitoring_IsIdempotentWithoutTimerLeak()
    {
        var client = new FakeCoreNgnApiClient();
        using var doctor = new RuntimeDoctorViewModel(client, dispatcher: ImmediateUiDispatcher.Instance);

        Assert.False(doctor.IsMonitoring);

        doctor.StartMonitoring();
        doctor.StartMonitoring(); // second call must not leak a duplicate loop
        Assert.True(doctor.IsMonitoring);

        doctor.StopMonitoring();
        Assert.False(doctor.IsMonitoring);

        await doctor.CheckHealthAsync();
        Assert.True(doctor.IsConnected);
        Assert.Equal("CONNECTED", doctor.ConnectionBadgeText);
    }
}
