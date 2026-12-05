using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

namespace CoreNGN.UI.Foundation;

/// <summary>
/// Shared HTTP client base for local Python daemons (<c>CoreNGN</c> and <c>asCoreNGN</c>).
/// Configures optional Bearer token authentication, enforces explicit <c>Content-Type: application/json</c>
/// on JSON requests, supports <see cref="MultipartFormDataContent"/> file uploads, and calls
/// <see cref="HttpResponseMessage.EnsureSuccessStatusCode"/> before deserializing with source-generated
/// <see cref="JsonTypeInfo{T}"/> metadata.
/// </summary>
public abstract class DaemonHttpClientBase : IDisposable, IAsyncDisposable
{
    private readonly HttpClient _http;
    private readonly bool _disposeHttp;
    private readonly string? _authToken;
    private bool _disposed;

    protected DaemonHttpClientBase(
        Uri baseUri,
        HttpClient? http = null,
        string? authToken = null,
        string? authTokenEnvVar = null,
        bool disposeHttp = true)
    {
        ArgumentNullException.ThrowIfNull(baseUri);
        BaseUri = baseUri;
        _http = http ?? new HttpClient();
        _disposeHttp = http is null || disposeHttp;

        var resolvedToken = !string.IsNullOrWhiteSpace(authToken)
            ? authToken
            : (!string.IsNullOrWhiteSpace(authTokenEnvVar)
                ? Environment.GetEnvironmentVariable(authTokenEnvVar)
                : null);

        _authToken = string.IsNullOrWhiteSpace(resolvedToken) ? null : resolvedToken.Trim();
        if (_authToken is not null && _http.DefaultRequestHeaders.Authorization is null)
        {
            _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", _authToken);
        }
    }

    public Uri BaseUri { get; }

    protected HttpClient Http => _http;

    protected string? AuthToken => _authToken;

    protected Uri BuildUri(string relativePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(relativePath);
        return new Uri(BaseUri, relativePath.StartsWith('/') ? relativePath : "/" + relativePath);
    }

    /// <summary>Creates a <see cref="ByteArrayContent"/> with explicit <c>Content-Type: application/json</c>.</summary>
    public static ByteArrayContent CreateJsonContent<T>(T value, JsonTypeInfo<T> typeInfo)
    {
        ArgumentNullException.ThrowIfNull(typeInfo);
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(value, typeInfo);
        var content = new ByteArrayContent(bytes);
        content.Headers.ContentType = new MediaTypeHeaderValue("application/json") { CharSet = "utf-8" };
        return content;
    }

    /// <summary>Creates an empty JSON object <c>{}</c> payload with explicit <c>Content-Type: application/json</c>.</summary>
    public static ByteArrayContent CreateEmptyJsonObjectContent()
    {
        var content = new ByteArrayContent("{}"u8.ToArray());
        content.Headers.ContentType = new MediaTypeHeaderValue("application/json") { CharSet = "utf-8" };
        return content;
    }

    protected async Task<TOut> SendGetAsync<TOut>(
        string relativePath,
        JsonTypeInfo<TOut> outTypeInfo,
        CancellationToken ct = default)
        where TOut : class
    {
        using var response = await _http.GetAsync(BuildUri(relativePath), ct).ConfigureAwait(false);
        return await ReadRequiredJsonBodyAsync(response, outTypeInfo, ct).ConfigureAwait(false);
    }

    protected async Task<TOut> SendPostJsonAsync<TIn, TOut>(
        string relativePath,
        TIn body,
        JsonTypeInfo<TIn> inTypeInfo,
        JsonTypeInfo<TOut> outTypeInfo,
        CancellationToken ct = default)
        where TOut : class
    {
        using var content = CreateJsonContent(body, inTypeInfo);
        using var response = await _http.PostAsync(BuildUri(relativePath), content, ct).ConfigureAwait(false);
        return await ReadRequiredJsonBodyAsync(response, outTypeInfo, ct).ConfigureAwait(false);
    }

    protected async Task<TOut> SendPostEmptyJsonAsync<TOut>(
        string relativePath,
        JsonTypeInfo<TOut> outTypeInfo,
        CancellationToken ct = default)
        where TOut : class
    {
        using var content = CreateEmptyJsonObjectContent();
        using var response = await _http.PostAsync(BuildUri(relativePath), content, ct).ConfigureAwait(false);
        return await ReadRequiredJsonBodyAsync(response, outTypeInfo, ct).ConfigureAwait(false);
    }

    protected async Task<TOut> SendMultipartFileAsync<TOut>(
        string relativePath,
        Stream fileStream,
        string fileName,
        string mediaType,
        JsonTypeInfo<TOut> outTypeInfo,
        IReadOnlyDictionary<string, string?>? extraFields = null,
        CancellationToken ct = default)
        where TOut : class
    {
        ArgumentNullException.ThrowIfNull(fileStream);
        ArgumentException.ThrowIfNullOrWhiteSpace(fileName);

        using var form = new MultipartFormDataContent();
        var streamContent = new StreamContent(fileStream);
        streamContent.Headers.ContentType = new MediaTypeHeaderValue(string.IsNullOrWhiteSpace(mediaType) ? "application/octet-stream" : mediaType);
        form.Add(streamContent, "file", Path.GetFileName(fileName));

        if (extraFields is not null)
        {
            foreach (var kv in extraFields)
            {
                if (!string.IsNullOrWhiteSpace(kv.Value))
                {
                    form.Add(new StringContent(kv.Value, Encoding.UTF8), kv.Key);
                }
            }
        }

        using var response = await _http.PostAsync(BuildUri(relativePath), form, ct).ConfigureAwait(false);
        return await ReadRequiredJsonBodyAsync(response, outTypeInfo, ct).ConfigureAwait(false);
    }

    public static async Task<TOut> ReadRequiredJsonBodyAsync<TOut>(
        HttpResponseMessage response,
        JsonTypeInfo<TOut> typeInfo,
        CancellationToken ct = default)
        where TOut : class
    {
        ArgumentNullException.ThrowIfNull(response);
        ArgumentNullException.ThrowIfNull(typeInfo);

        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var result = await JsonSerializer.DeserializeAsync(stream, typeInfo, ct).ConfigureAwait(false);
        return result ?? throw new InvalidOperationException($"Daemon returned an empty JSON body for {typeInfo.Type.Name}.");
    }

    public virtual void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        if (_disposeHttp)
            _http.Dispose();
    }

    public virtual ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
