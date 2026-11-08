using System.Globalization;
using Avalonia.Data.Converters;
using Avalonia.Media;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop.Converters;

/// <summary>
/// Converts a DAG node's <see cref="NodeState"/> into the lifecycle fill brush for canvas ellipses.
/// Running → cyan, PausedIntercepted → amber, Completed → emerald, Failed → rose, Idle/default → grey.
/// </summary>
public sealed class NodeStateToBrushConverter : IValueConverter
{
    private static readonly SolidColorBrush Running = new(Color.Parse("#FF39C6D6"));
    private static readonly SolidColorBrush PausedIntercepted = new(Color.Parse("#FFF2B34E"));
    private static readonly SolidColorBrush Completed = new(Color.Parse("#FF4FC08D"));
    private static readonly SolidColorBrush Failed = new(Color.Parse("#FFE5484D"));
    private static readonly SolidColorBrush Idle = new(Color.Parse("#FF5C5C70"));

    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        NodeState state = value is NodeState s ? s : NodeState.Idle;

        return state switch
        {
            NodeState.Running => Running,
            NodeState.PausedIntercepted => PausedIntercepted,
            NodeState.Completed => Completed,
            NodeState.Failed => Failed,
            _ => Idle, // Idle / unknown → default grey.
        };
    }

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}
