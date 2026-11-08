using Avalonia.Controls;
using Avalonia.Markup.Xaml;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop;

/// <summary>Application shell window: starts/stops the daemon monitors with its lifetime.</summary>
public partial class MainWindow : Window
{
    private MainViewModel? _vm;

    public MainWindow()
    {
        InitializeComponent();
    }

    protected override void OnOpened(EventArgs e)
    {
        base.OnOpened(e);

        if (DataContext is MainViewModel vm)
        {
            _vm = vm;
            vm.StartMonitoring(); // health poll + tracer SSE pump.
        }
    }

    protected override void OnClosed(EventArgs e)
    {
        base.OnClosed(e);
        _vm?.StopMonitoring();
    }

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
