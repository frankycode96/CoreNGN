using Avalonia.Interactivity;
using Avalonia.Markup.Xaml;

namespace CoreNGN.UI.Desktop.Views;

/// <summary>Runtime Doctor tab: starts the telemetry SSE pump + health poll with the view's lifetime.</summary>
public partial class RuntimeDoctorView : Avalonia.Controls.UserControl
{
    private CancellationTokenSource? _telemetryCts;

    public RuntimeDoctorView() => InitializeComponent();

    protected override void OnLoaded(RoutedEventArgs e)
    {
        base.OnLoaded(e);

        if (DataContext is CoreNGN.UI.Core.ViewModels.RuntimeDoctorViewModel vm && _telemetryCts is null)
        {
            _telemetryCts = new CancellationTokenSource();
            vm.StartMonitoring(); // 5s health poll.
            _ = ConsumeTelemetryAsync(vm, _telemetryCts.Token); // live gauges.
        }
    }

    private static async Task ConsumeTelemetryAsync(CoreNGN.UI.Core.ViewModels.RuntimeDoctorViewModel vm, CancellationToken cancellationToken)
    {
        try
        {
            await vm.ConsumeTelemetryAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // view detached: expected.
        }
    }

    protected override void OnUnloaded(RoutedEventArgs e)
    {
        base.OnUnloaded(e);

        _telemetryCts?.Cancel();
        _telemetryCts = null;
    }

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
