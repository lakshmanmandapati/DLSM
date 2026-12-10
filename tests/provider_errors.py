"""Minimal provider-shaped failures used by offline transport tests."""


class APIStatusError(RuntimeError):
    def __init__(self, message, *, response, body):
        super().__init__(message)
        self.response = response
        self.status_code = response.status_code
        self.body = body


class AuthenticationError(APIStatusError):
    pass


class RateLimitError(APIStatusError):
    pass


class APITimeoutError(TimeoutError):
    def __init__(self, request=None):
        super().__init__("synthetic provider timeout")
        self.request = request


class APIConnectionError(ConnectionError):
    def __init__(self, request=None, message="synthetic provider connection failure"):
        super().__init__(message)
        self.request = request
