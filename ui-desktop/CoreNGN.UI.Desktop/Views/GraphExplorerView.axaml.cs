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

    private async void OnProjectsExpanded(object? sender, RoutedEventArgs e)
    {
        if (_boundVm is { } vm && vm.RefreshProjectsCommand.CanExecute(null))
            await vm.RefreshProjectsCommand.ExecuteAsync(null);
    }

    private async void OnBrowseFolderClick(object? sender, RoutedEventArgs e)
    {
        if (_boundVm is { } vm && await PickFolderAsync("Select Repository Folder to Index") is { } path && ReferenceEquals(vm, _boundVm))
            vm.SetSelectedFolderPath(path);
    }

    private async void OnBrowseProjectFolderClick(object? sender, RoutedEventArgs e)
    {
        if (_boundVm is { } vm && await PickFolderAsync("Select Project Folder") is { } path && ReferenceEquals(vm, _boundVm))
            vm.ProjectRootInput = path;
    }

    private async Task<string?> PickFolderAsync(string title)
    {
        var topLevel = TopLevel.GetTopLevel(this);
        if (topLevel?.StorageProvider is null)
            return null;

        IStorageFolder? suggestedStart = null;
        const string defaultProjectsRoot = "/home/franco/Progetti";
        if (Directory.Exists(defaultProjectsRoot))
            suggestedStart = await topLevel.StorageProvider.TryGetFolderFromPathAsync(defaultProjectsRoot);

        var folders = await topLevel.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = title,
            AllowMultiple = false,
            SuggestedStartLocation = suggestedStart,
        });

        return folders.FirstOrDefault()?.TryGetLocalPath();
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
