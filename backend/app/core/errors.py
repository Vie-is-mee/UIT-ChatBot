"""Typed domain, security, and infrastructure errors for UIT-ChatBot V2."""
from __future__ import annotations


class RagError(Exception):
    error_code: str = "internal_error"
    http_status: int = 500
    retryable: bool = False

    def __init__(self, safe_message: str, *, error_code: str | None = None, http_status: int | None = None, retryable: bool | None = None):
        super().__init__(safe_message)
        self.safe_message = safe_message
        if error_code is not None:
            self.error_code = error_code
        if http_status is not None:
            self.http_status = http_status
        if retryable is not None:
            self.retryable = retryable


class ValidationError(RagError):
    error_code = "invalid_input"
    http_status = 400
    retryable = False


class AuthError(RagError):
    error_code = "unauthorized"
    http_status = 401
    retryable = False


class ForbiddenError(RagError):
    error_code = "forbidden"
    http_status = 403
    retryable = False


class NotFoundError(RagError):
    error_code = "not_found"
    http_status = 404
    retryable = False


class ConflictError(RagError):
    error_code = "conflict"
    http_status = 409
    retryable = False


class PayloadTooLargeError(RagError):
    error_code = "payload_too_large"
    http_status = 413
    retryable = False


class RateLimitError(RagError):
    error_code = "rate_limited"
    http_status = 429
    retryable = True

    def __init__(self, safe_message: str = "Too many requests.", *, retry_after: int = 10):
        super().__init__(safe_message)
        self.retry_after = retry_after


class OverloadError(RagError):
    error_code = "server_overloaded"
    http_status = 429
    retryable = True

    def __init__(self, safe_message: str = "Server queue full.", *, retry_after: int = 2):
        super().__init__(safe_message)
        self.retry_after = retry_after


class ProviderUnavailableError(RagError):
    error_code = "provider_unavailable"
    http_status = 503
    retryable = True


class IndexIncompatibleError(RagError):
    error_code = "index_incompatible"
    http_status = 503
    retryable = False


class BudgetExceededError(RagError):
    error_code = "deadline_exceeded"
    http_status = 504
    retryable = True


class UnsafeEgressError(RagError):
    error_code = "unsafe_egress_blocked"
    http_status = 403
    retryable = False
