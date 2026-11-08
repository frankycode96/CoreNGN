using Avalonia.Markup.Xaml;

namespace CoreNGN.UI.Desktop.Views;

/// <summary>Recall tab: query box, branch selector, results grid and context payload preview.</summary>
public partial class RecallView : Avalonia.Controls.UserControl
{
    public RecallView() => InitializeComponent();

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
