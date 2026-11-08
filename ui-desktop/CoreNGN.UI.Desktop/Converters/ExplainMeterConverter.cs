using System.Globalization;
using Avalonia.Data.Converters;
using CoreNGN.UI.Core.Models;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop.Converters;

/// <summary>
/// Converts an <see cref="ExplainCandidate"/> into a pixel width for the Explain Breakdown meters.
/// ConverterParameter: "bm25" (lexical share) or "vector" (cosine share); result is [0, TrackWidth] px.
/// </summary>
public sealed class ExplainMeterConverter : IValueConverter
{
    /// <summary>Meter track width in px; the fill bar scales to this.</summary>
    public const double TrackWidth = 140;

    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        if (value is not ExplainCandidate candidate)
            return 0.0;

        var share = parameter?.ToString() switch
        {
            "bm25" => MemoryVaultViewModel.Bm25Share(candidate),
            "vector" => MemoryVaultViewModel.VectorShare(candidate),
            _ => 0,
        };

        return Math.Clamp(share * TrackWidth, 0, TrackWidth);
    }

    public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture) => throw new NotSupportedException();
}
