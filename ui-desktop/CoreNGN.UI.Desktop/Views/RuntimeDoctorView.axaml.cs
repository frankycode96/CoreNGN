using Avalonia.Interactivity;
using Avalonia.Markup.Xaml;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop.Views;

/// <summary>Runtime Doctor tab: starts and stops the telemetry SSE pump + health poll with the view's visual-tree lifetime.</summary>
public partial class RuntimeDoctorView : Avalonia.Controls.UserControl
{
    private CancellationTokenSource? _telemetryCts;

    public RuntimeDoctorView() => InitializeComponent();

    protected override void OnLoaded(RoutedEventArgs e)
    {
        base.OnLoaded(e);

        if (DataContext is RuntimeDoctorViewModel vm && _telemetryCts is null)
        {
            _telemetryCts = new CancellationTokenSource();
            vm.StartMonitoring();
            _ = ConsumeTelemetryAsync(vm, _telemetryCts.Token);
        }
    }

    private static async Task ConsumeTelemetryAsync(RuntimeDoctorViewModel vm, CancellationToken cancellationToken)
    {
        try
        {
            await vm.ConsumeTelemetryAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // View detached from visual tree: expected.
        }
    }

    protected override void OnUnloaded(RoutedEventArgs e)
    {
        base.OnUnloaded(e);

        if (DataContext is RuntimeDoctorViewModel vm)
            vm.StopMonitoring();

        var cts = _telemetryCts;
        _telemetryCts = null;
        if (cts is not null)
        {
            try
            {
                cts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
            finally
            {
                cts.Dispose();
            }
        }
    }

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
