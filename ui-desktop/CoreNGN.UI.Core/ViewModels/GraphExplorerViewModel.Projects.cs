using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CoreNGN.UI.Core.Models;

namespace CoreNGN.UI.Core.ViewModels;

public partial class GraphExplorerViewModel
{
    public ObservableCollection<ProjectDto> Projects { get; } = new();
    [ObservableProperty] private ProjectDto? _selectedProject;
    [ObservableProperty] private string _projectNameInput = "";
    [ObservableProperty] private string _projectRootInput = "";
    [ObservableProperty] private bool _projectBusy;
    [ObservableProperty] private string _projectStatus = "Refresh to see registered projects.";
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasProjectMovePrompt))]
    private string? _projectMovePrompt;
    public bool HasProjectMovePrompt => ProjectMovePrompt is not null;

    partial void OnSelectedProjectChanged(ProjectDto? value) => ProjectMovePrompt = null;
    partial void OnProjectRootInputChanged(string value) => ProjectMovePrompt = null;

    [RelayCommand]
    private Task RefreshProjectsAsync(CancellationToken token)
    {
        ProjectMovePrompt = null;
        return RunProjectActionAsync("Loading projects…", () => LoadProjectsAsync(SelectedProject?.Id, token), token);
    }

    [RelayCommand]
    private Task RegisterProjectAsync(CancellationToken token)
    {
        ProjectMovePrompt = null;
        var name = ProjectNameInput.Trim();
        var root = ProjectRootInput.Trim();
        if (name.Length == 0 || root.Length == 0)
        {
            ProjectStatus = "Enter a project name and folder first.";
            return Task.CompletedTask;
        }
        return RunProjectActionAsync("Registering project…", async () =>
        {
            var project = await _client.RegisterProjectAsync(new(name, root), token);
            await LoadProjectsAsync(project.Id, token);
            ProjectStatus = "Project registered. No indexing was started.";
        }, token);
    }

    [RelayCommand]
    private void MoveProject()
    {
        var project = SelectedProject;
        var root = ProjectRootInput.Trim();
        if (project is null || root.Length == 0 || root == project.Root)
        {
            ProjectStatus = "Select a registered project and enter a different folder.";
            return;
        }
        ProjectMovePrompt = $"Move {project.Name} from {project.Root} to {root}? Memory stays with the project. Its index must be rebuilt.";
    }

    [RelayCommand]
    private Task ConfirmProjectMoveAsync(CancellationToken token)
    {
        var project = SelectedProject;
        if (ProjectMovePrompt is null || project is null)
            return Task.CompletedTask;
        var root = ProjectRootInput.Trim();
        ProjectMovePrompt = null;
        return RunProjectActionAsync("Moving project…", async () =>
        {
            var moved = await _client.MoveProjectAsync(project.Id, new(root), token);
            await LoadProjectsAsync(moved.Id, token);
            ProjectStatus = "Project folder updated. No indexing was started.";
        }, token);
    }

    [RelayCommand]
    private void CancelProjectMove() => ProjectMovePrompt = null;

    private async Task LoadProjectsAsync(string? selectedId, CancellationToken token)
    {
        var projects = await _client.ListProjectsAsync(token);
        Projects.Clear();
        foreach (var project in projects)
            Projects.Add(project);
        SelectedProject = Projects.FirstOrDefault(p => p.Id == selectedId);
        ProjectStatus = Projects.Count == 0 ? "No registered projects." : $"{Projects.Count} registered project(s).";
    }

    private async Task RunProjectActionAsync(string loading, Func<Task> action, CancellationToken token)
    {
        if (ProjectBusy)
            return;
        ProjectBusy = true;
        ProjectStatus = loading;
        try { await action(); }
        catch (OperationCanceledException) when (token.IsCancellationRequested) { ProjectStatus = "Request cancelled. Refresh to check the latest state."; }
        catch (Exception ex) { ProjectStatus = $"Project request failed: {ex.Message}"; }
        finally { ProjectBusy = false; }
    }
}
