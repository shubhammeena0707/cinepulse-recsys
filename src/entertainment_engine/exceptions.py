"""Custom domain exceptions for Entertainment Engine."""


class EntertainmentEngineError(Exception):
    """Base exception for all Entertainment Engine errors."""


class DownloadError(EntertainmentEngineError):
    """Raised when downloading or verifying external data fails."""


class DataValidationError(EntertainmentEngineError):
    """Raised when ingested or cleaned data fails schema or quality checks."""


class TitleNotFound(EntertainmentEngineError):
    """Raised when a requested movie title cannot be matched in the catalog."""

    def __init__(self, query: str, suggestions: list[str] | None = None) -> None:
        self.query = query
        self.suggestions = suggestions or []
        hint = ", ".join(self.suggestions) if self.suggestions else "no close match"
        super().__init__(f"Title not found: '{query}' (did you mean: {hint}?)")


class AmbiguousTitle(EntertainmentEngineError):
    """Raised when a movie title matches multiple distinct films."""

    def __init__(self, query: str, candidates: list[str]) -> None:
        self.query = query
        self.candidates = candidates
        options = "; ".join(candidates)
        super().__init__(
            f"Ambiguous title '{query}' matches multiple films. Please specify one: {options}"
        )


class InsufficientCandidates(EntertainmentEngineError):
    """Raised when even the fallback chain cannot yield the requested count."""
