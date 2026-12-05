"""Errors shared by the media service and backend adapters."""

class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.status = status
        self.code = code
        self.message = message or code


class JobCancelledError(Exception):
    """Raised when a job is cancelled at a denoising step boundary."""
