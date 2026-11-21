using System.Diagnostics;
using Avalonia.Controls;
using CoreNGN.UI.Core.ViewModels;

namespace CoreNGN.UI.Desktop.Views;

public partial class GraphExplorerView : UserControl
{
    private GraphExplorerViewModel? _boundVm;

    public GraphExplorerView()
    {
        InitializeComponent();
        DataContextChanged += OnDataContextChanged;
    }

    private void OnDataContextChanged(object? sender, EventArgs e)
    {
        if (_boundVm is not null)
            _boundVm.HtmlExportReady -= OpenExportedHtml;

        _boundVm = DataContext as GraphExplorerViewModel;
        if (_boundVm is not null)
            _boundVm.HtmlExportReady += OpenExportedHtml;
    }

    private static void OpenExportedHtml(string htmlPath)
    {
        if (string.IsNullOrWhiteSpace(htmlPath) || !File.Exists(htmlPath))
            return;
        try
        {
            Process.Start(new ProcessStartInfo(htmlPath) { UseShellExecute = true });
        }
        catch
        {
            // Browser open is best-effort on desktop systems.
        }
    }
}
