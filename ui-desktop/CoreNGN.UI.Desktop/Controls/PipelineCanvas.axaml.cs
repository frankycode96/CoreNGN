using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Markup.Xaml;

namespace CoreNGN.UI.Desktop.Controls;

/// <summary>
/// 4-node macro-FSM DAG canvas: Context_Loader → SubWorker_Node → System1_Gatekeeper → Episodic_Consolidator.
/// While <see cref="IsPulsing"/> is true, pulses the opacity of every node border (DispatcherTimer sine wave).
/// </summary>
public partial class PipelineCanvas : UserControl
{
    private readonly List<Border> _nodeBorders = [];
    private Avalonia.Threading.DispatcherTimer? _pulseTimer;

    /// <summary>Binds to TracerCanvasViewModel.IsPulsing: true while any node is Running / PausedIntercepted.</summary>
    public bool IsPulsing { get; set; }

    public PipelineCanvas()
    {
        InitializeComponent();
        // Named node borders (x:Name lookups — no XAML codegen in this project).
        _nodeBorders.Add(this.FindControl<Border>("NodeContextLoader")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeSubWorker")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeGatekeeper")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeConsolidator")!);
    }

    protected override void OnLoaded(RoutedEventArgs e)
    {
        base.OnLoaded(e);

        if (IsPulsing)
            StartPulse();
    }

    protected override void OnUnloaded(RoutedEventArgs e)
    {
        base.OnUnloaded(e);

        StopPulse();
    }

    /// <summary>Starts the opacity pulse on every node border (0.55–1.0 sine, ~2 Hz).</summary>
    private void StartPulse()
    {
        if (_pulseTimer is not null)
            return; // already pulsing.

        var start = DateTime.UtcNow;
        _pulseTimer = new Avalonia.Threading.DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
        _pulseTimer.Tick += (_, _) =>
        {
            double t = (DateTime.UtcNow - start).TotalSeconds;
            // Sine wave mapped to [0.55, 1.0], period 1.2s.
            double opacity = 0.775 + 0.225 * Math.Cos(t * (2 * Math.PI) / 1.2);

            foreach (var border in _nodeBorders)
                border.Opacity = opacity;
        };

        _pulseTimer.Start();
    }

    /// <summary>Stops the pulse and restores full opacity.</summary>
    private void StopPulse()
    {
        if (_pulseTimer is null)
            return;

        _pulseTimer.Stop();
        _pulseTimer = null;

        foreach (var border in _nodeBorders)
            border.Opacity = 1.0;
    }

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
