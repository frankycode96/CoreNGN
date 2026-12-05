using System;
using System.Net.Http;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Threading;
using CoreNGN.UI.Core.Services;
using CoreNGN.UI.Core.ViewModels;
using CoreNGN.UI.Desktop.Services;
using CoreNGN.UI.Desktop.Views;

namespace CoreNGN.UI.Desktop;

public partial class App : Avalonia.Application
{
    private ICoreNgnApiClient? _client;

    public override void Initialize()
    {
        InitializeComponent();
    }

    public override void OnFrameworkInitializationCompleted()
    {
        if (this.ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var daemonUri = BackendManager.GetDefaultDaemonUri();
            var splashView = new SplashScreenView();
            var splashWindow = new Window
            {
                Title = "CoreNGN Launcher",
                Width = 560,
                Height = 360,
                WindowStartupLocation = WindowStartupLocation.CenterScreen,
                CanResize = false,
                SystemDecorations = SystemDecorations.BorderOnly,
                Content = splashView
            };

            desktop.MainWindow = splashWindow;
            splashWindow.Show();

            _ = Task.Run(async () =>
            {
                try
                {
                    await BackendManager.EnsureRunningAsync(
                        daemonUri,
                        status => splashView.UpdateStatus(status)
                    ).ConfigureAwait(false);

                    await Task.Delay(400).ConfigureAwait(false);
                }
                catch
                {
                }

                Dispatcher.UIThread.Post(() =>
                {
                    var http = new HttpClient { BaseAddress = daemonUri };
                    _client = new CoreNgnApiClient(http, daemonUri);

                    var llmBaseUrl = Environment.GetEnvironmentVariable("CORENGN_LLM_URL");
                    var mainVm = new MainViewModel(
                        _client,
                        string.IsNullOrWhiteSpace(llmBaseUrl) ? null : llmBaseUrl,
                        AvaloniaUiDispatcher.Instance);

                    var mainWindow = new MainWindow { DataContext = mainVm };
                    desktop.MainWindow = mainWindow;
                    mainWindow.Show();

                    splashWindow.Close();
                });
            });

            desktop.Exit += (_, _) =>
            {
                _client?.DisposeAsync().AsTask().GetAwaiter().GetResult();
                BackendManager.KillSpawnedDaemon();
            };
        }

        base.OnFrameworkInitializationCompleted();
    }

    private void InitializeComponent() => AvaloniaXamlLoader.Load(this);
}
