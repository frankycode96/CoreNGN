using Avalonia.Controls;
using Avalonia.Markup.Xaml;
using Avalonia.Threading;

namespace CoreNGN.UI.Desktop.Views;

public partial class SplashScreenView : UserControl
{
    private TextBlock? _statusText;

    public SplashScreenView()
    {
        AvaloniaXamlLoader.Load(this);
        _statusText = this.FindControl<TextBlock>("StatusText");
    }

    public void UpdateStatus(string message)
    {
        Dispatcher.UIThread.Post(() =>
        {
            if (_statusText is not null)
            {
                _statusText.Text = message;
            }
        });
    }
}
