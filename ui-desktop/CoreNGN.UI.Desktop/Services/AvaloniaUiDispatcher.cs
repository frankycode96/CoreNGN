using System;
using System.Threading.Tasks;
using Avalonia.Threading;
using CoreNGN.UI.Core.Services;

namespace CoreNGN.UI.Desktop.Services;

/// <summary>
/// Production UI dispatcher backed by Avalonia's <see cref="Dispatcher.UIThread"/>.
/// </summary>
public sealed class AvaloniaUiDispatcher : IUiDispatcher
{
    public static AvaloniaUiDispatcher Instance { get; } = new();

    public void Post(Action action)
    {
        ArgumentNullException.ThrowIfNull(action);
        if (Dispatcher.UIThread.CheckAccess())
        {
            action();
            return;
        }

        Dispatcher.UIThread.Post(action);
    }

    public Task InvokeAsync(Func<Task> action)
    {
        ArgumentNullException.ThrowIfNull(action);
        if (Dispatcher.UIThread.CheckAccess())
            return action();

        return Dispatcher.UIThread.InvokeAsync(action);
    }
}
