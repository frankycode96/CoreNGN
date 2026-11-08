using Avalonia;

namespace CoreNGN.UI.Desktop;

internal static class Program
{
    /// <summary>Avalonia bootstrap: standard desktop lifetime.</summary>
    [STAThread]
    public static void Main(string[] args) => BuildAvaloniaApp()
        .StartWithClassicDesktopLifetime(args);

    /// <summary>Builds the Avalonia app builder (used by tests and the entry point).</summary>
    public static AppBuilder BuildAvaloniaApp()
        => AppBuilder.Configure<App>()
            .UsePlatformDetect()
            .WithInterFont()
            .LogToTrace();
}
