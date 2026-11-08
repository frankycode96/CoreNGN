using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Markup.Xaml;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop.Views;

/// <summary>
/// DAG canvas view: renders the 4 macro-FSM nodes and pulses their opacity (DispatcherTimer sine wave)
/// while <see cref="TracerCanvasViewModel.IsPulsing"/> is true (any node Running / PausedIntercepted).
/// Also synchronizes the time-travel draft editor text two-way with <c>InterceptCandidateDraft</c>
/// (AvaloniaEdit.TextEditor has no bindable Text property, so sync happens here).
/// </summary>
public partial class TracerCanvasView : UserControl
{
    private readonly List<Border> _nodeBorders = [];
    private Avalonia.Threading.DispatcherTimer? _pulseTimer;

    /// <summary>The candidate draft editor (x:Name="DraftEditor"); null until XAML is loaded.</summary>
    private AvaloniaEdit.TextEditor? _draftEditor;

    /// <summary>The currently wired viewmodel (for unwiring on DataContext changes).</summary>
    private TracerCanvasViewModel? _currentVm;

    /// <summary>Re-entrancy guard: suppresses editor→VM updates while a VM→editor sync is in progress.</summary>
    private bool _syncingDraftFromVm;

    public TracerCanvasView()
    {
        InitializeComponent();
        // Named node borders (x:Name lookups — no XAML codegen in this project).
        _nodeBorders.Add(this.FindControl<Border>("NodeContextLoader")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeSubWorker")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeGatekeeper")!);
        _nodeBorders.Add(this.FindControl<Border>("NodeConsolidator")!);

        // Time-travel draft editor (Phase D): C# syntax highlighting for the candidate artifact.
        _draftEditor = this.FindControl<AvaloniaEdit.TextEditor>("DraftEditor");
        if (_draftEditor is not null)
            _draftEditor.SyntaxHighlighting = AvaloniaEdit.Highlighting.HighlightingManager.Instance.GetDefinitionByExtension("cs");

        DataContextChanged += OnDataContextChanged;
    }

    protected override void OnUnloaded(RoutedEventArgs e)
    {
        base.OnUnloaded(e);

        StopPulse();
    }

    /// <summary>Wires / unwires the VM: pulse subscription + two-way draft editor synchronization.</summary>
    private void OnDataContextChanged(object? sender, EventArgs e)
    {
        if (_currentVm is not null)
            Unwire(_currentVm);

        _currentVm = DataContext as TracerCanvasViewModel;

        if (_currentVm is not null)
            Wire(_currentVm);
    }

    private void Wire(TracerCanvasViewModel vm)
    {
        vm.PropertyChanged += OnVmPropertyChanged;

        // Seed the editor with the current candidate draft.
        if (_draftEditor is not null)
            SetDraftEditorText(vm.InterceptCandidateDraft);

        if (_draftEditor is not null)
            _draftEditor.TextChanged += OnDraftEditorTextChanged;
    }

    private void Unwire(TracerCanvasViewModel vm)
    {
        vm.PropertyChanged -= OnVmPropertyChanged;

        if (_draftEditor is not null)
            _draftEditor.TextChanged -= OnDraftEditorTextChanged;
    }

    private void OnVmPropertyChanged(object? sender, System.ComponentModel.PropertyChangedEventArgs e)
    {
        var vm = DataContext as TracerCanvasViewModel;
        if (vm is null)
            return;

        switch (e.PropertyName)
        {
            case nameof(TracerCanvasViewModel.IsPulsing):
                if (vm.IsPulsing is true)
                    StartPulse();
                else
                    StopPulse();
                break;

            // VM → editor: the daemon pushed a new candidate draft (or reset it).
            case nameof(TracerCanvasViewModel.InterceptCandidateDraft):
                SetDraftEditorText(vm.InterceptCandidateDraft);
                break;
        }
    }

    /// <summary>Editor → VM: operator edited the candidate draft in place.</summary>
    private void OnDraftEditorTextChanged(object? sender, EventArgs e)
    {
        if (_syncingDraftFromVm || DataContext is not TracerCanvasViewModel vm)
            return;

        vm.InterceptCandidateDraft = _draftEditor?.Text ?? "";
    }

    /// <summary>Pushes text into the editor without triggering a VM update (guarded).</summary>
    private void SetDraftEditorText(string? text)
    {
        if (_draftEditor is null || _syncingDraftFromVm)
            return;

        _syncingDraftFromVm = true;
        try
        {
            _draftEditor.Text = text ?? "";
        }
        finally
        {
            _syncingDraftFromVm = false;
        }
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
