using Avalonia.Markup.Xaml;

namespace CoreNGN.UI.Desktop.Views;

/// <summary>Memory Vault tab: facts + episodes grids with pin / forget / prune commands.</summary>
public partial class MemoryVaultView : Avalonia.Controls.UserControl
{
    public MemoryVaultView() => InitializeComponent();

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
