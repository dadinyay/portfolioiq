"""
Patches curl_cffi (used by yfinance) to disable SSL verification on systems
with missing or untrusted CA bundles (common on corporate Windows machines).
Must be imported before yfinance.
"""
import os
import certifi

# Point curl's CA bundle to certifi's bundle first (preferred)
os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

# If certifi bundle still doesn't satisfy the cert chain, fall back to
# monkey-patching curl_cffi.Session to skip verification entirely.
try:
    import curl_cffi.requests as _cffi
    _Orig = _cffi.Session

    class _NoVerifySession(_Orig):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("verify", False)
            super().__init__(*args, **kwargs)

        def request(self, *args, **kwargs):
            kwargs.setdefault("verify", False)
            return super().request(*args, **kwargs)

    _cffi.Session = _NoVerifySession
except Exception:
    pass

# Also silence urllib3 InsecureRequestWarning if requests is used
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except Exception:
    pass
