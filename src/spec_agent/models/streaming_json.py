"""Incremental detector for a closed top-level JSON object in text chunks."""

from __future__ import annotations


class JsonObjectStreamDetector:
    """Detect the first balanced top-level ``{...}`` across arbitrary chunks.

    This lexer only detects the structural closing brace; callers must still
    run a strict JSON parser on the complete accumulated text. Data after the
    first closing brace is intentionally ignored here so the final parser can
    reject trailing non-whitespace bytes.
    """

    def __init__(self) -> None:
        self.depth = 0
        self.started = False
        self.complete = False
        self.invalid_prefix = False
        self.in_string = False
        self.escape = False

    def feed(self, chunk: str) -> bool:
        if not isinstance(chunk, str):
            raise TypeError("JSON stream chunks must be strings")
        for character in chunk:
            if self.complete or self.invalid_prefix:
                break
            if not self.started:
                if character.isspace():
                    continue
                if character != "{":
                    self.invalid_prefix = True
                    break
                self.started = True
                self.depth = 1
                continue
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif character == "\\":
                    self.escape = True
                elif character == '"':
                    self.in_string = False
                continue
            if character == '"':
                self.in_string = True
            elif character == "{":
                self.depth += 1
            elif character == "}":
                self.depth -= 1
                if self.depth < 0:
                    self.invalid_prefix = True
                    break
                if self.depth == 0:
                    self.complete = True
        return self.complete
