"""One small download helper shared by the FDIC and macro loaders."""

from urllib.request import Request, urlopen


def download(url: str) -> bytes:
    # The standard library trusts the operating system's certificates, so this
    # also works behind antivirus or company proxies that re-sign HTTPS traffic.
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; bank-forecaster)"})
    with urlopen(request, timeout=60) as response:  # raises on HTTP errors
        return response.read()
