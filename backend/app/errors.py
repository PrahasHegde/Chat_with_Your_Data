"""Errors whose message is safe and useful to show to the person using the app."""


class AppError(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFound(AppError):
    status_code = 404


class Conflict(AppError):
    status_code = 409


class TooLarge(AppError):
    status_code = 413


class UnsupportedType(AppError):
    status_code = 415


class ParseError(AppError):
    status_code = 422


class LLMError(AppError):
    status_code = 502
