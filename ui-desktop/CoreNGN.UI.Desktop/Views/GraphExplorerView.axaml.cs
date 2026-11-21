using System.Diagnostics;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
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

    private async void OnBrowseFolderClick(object? sender, RoutedEventArgs e)
    {
        var topLevel = TopLevel.GetTopLevel(this);
        if (topLevel?.StorageProvider is null || _boundVm is null)
            return;

        IStorageFolder? suggestedStart = null;
        const string defaultProjectsRoot = "/home/franco/Progetti";
        if (Directory.Exists(defaultProjectsRoot))
            suggestedStart = await topLevel.StorageProvider.TryGetFolderFromPathAsync(defaultProjectsRoot);

        var folders = await topLevel.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Select Repository Folder to Index",
            AllowMultiple = false,
            SuggestedStartLocation = suggestedStart,
        });

        var chosen = folders.FirstOrDefault();
        var localPath = chosen?.TryGetLocalPath();
        if (!string.IsNullOrWhiteSpace(localPath))
            _boundVm.SetSelectedFolderPath(localPath);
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
