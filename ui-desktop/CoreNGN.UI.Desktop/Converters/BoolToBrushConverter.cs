using System.Globalization;
using Avalonia.Data.Converters;
using Avalonia.Media;

namespace CoreNGN.UI.Desktop.Converters;

/// <summary>
/// Converts a bool into <see cref="TrueBrush"/> / <see cref="FalseBrush"/> for status dots
/// (daemon health indicator, token-budget inclusion badge). Defaults: emerald true, rose false.
/// </summary>
public sealed class BoolToBrushConverter : IValueConverter
{
    public IBrush TrueBrush { get; set; } = new SolidColorBrush(Color.Parse("#FF4FC08D"));

    public IBrush FalseBrush { get; set; } = new SolidColorBrush(Color.Parse("#FFE5484D"));

    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        => value is true ? TrueBrush : FalseBrush;

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}
