namespace CoreNGN.UI.Foundation;

/// <summary>
/// Abstraction for marshaling UI state mutations onto the UI thread.
/// Implemented by <c>AvaloniaUiDispatcher</c> in desktop hosts and <see cref="ImmediateUiDispatcher"/> in unit tests.
/// </summary>
public interface IUiDispatcher
{
    /// <summary>Posts a synchronous action onto the UI thread.</summary>
    void Post(Action action);

    /// <summary>Invokes an asynchronous action on the UI thread and awaits its completion.</summary>
    Task InvokeAsync(Func<Task> action);
}

/// <summary>
/// Synchronous inline dispatcher used in unit tests and headless contexts.
/// </summary>
public sealed class ImmediateUiDispatcher : IUiDispatcher
{
    public static ImmediateUiDispatcher Instance { get; } = new();

    public void Post(Action action)
    {
        ArgumentNullException.ThrowIfNull(action);
        action();
    }

    public Task InvokeAsync(Func<Task> action)
    {
        ArgumentNullException.ThrowIfNull(action);
        return action();
    }
}
