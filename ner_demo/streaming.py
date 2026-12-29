"""Session-isolated PII buffering. No text is released before final detection."""

import argparse
import time
import uuid
from collections.abc import Sequence
from typing import Any, Self

from ner_demo.core import validate_span
from ner_demo.models import load_gliner, load_or_exit


class BufferedPII:
    """Hold the whole text of a session and release it masked at the end.

    The memory is bounded, but the reader waits for the complete input. A finite chunk lookbehind cannot guarantee detection of arbitrarily long PII.
    Use a separately validated incremental release policy if latency demands it.
    This prevents premature release, not detector false negatives.
    """

    def __init__(
        self, model: Any, labels: Sequence[str], max_chars: int = 16000
    ) -> None:
        self.model, self.labels = model, list(labels)
        self.session_id = str(uuid.uuid4())
        self.text, self.pending, self.closed = "", "", False
        self.max_chars = max_chars
        self.started = time.perf_counter()
        self.release_delay_ms = None

    def push(self, chunk: str) -> str:
        if self.closed:
            raise ValueError("session is closed")
        try:
            if (
                not isinstance(chunk, str)
                or not chunk
                or len(self.text) + len(chunk) > self.max_chars
            ):
                raise ValueError("chunk is empty, invalid, or exceeds session bound")
            self.text += chunk
            # The session API ignores whitespace-only chunks, which would shift
            # every later offset. Hold them until a chunk with visible text.
            self.pending += chunk
            if not self.pending.strip():
                return ""
            if hasattr(self.model, "data_processor"):
                processor = self.model.data_processor
                # finish() runs GLiNER over the whole text, which keeps only the
                # first max_len words and releases the rest unscanned.
                words = sum(1 for _ in processor.words_splitter(self.text))
                if words > self.model.config.max_len:
                    raise ValueError("session exceeds the model word limit")
                token_count = len(
                    processor.transformer_tokenizer.encode(
                        self.text + " " + " ".join(self.labels)
                    )
                )
                if token_count + 64 > self.model.config.max_len:
                    raise ValueError("session exceeds conservative model token budget")
            snapshot = self.model.inference(
                [self.pending], self.labels, session_id=[self.session_id], threshold=0.5
            )[0]
            self.pending = ""
            for entity in snapshot:
                validate_span(self.text, entity, self.labels)
            return ""  # Do not expose intermediate spans or source text to downstream output.
        except BaseException:
            self.close()
            raise

    def finish(self) -> str:
        if self.closed:
            raise ValueError("session is closed")
        try:
            # The API requires a nonempty new chunk for recompute. A stateless
            # complete-text pass flushes pending entities without injecting text.
            entities = (
                self.model.predict_entities(self.text, self.labels, threshold=0.5)
                if self.text
                else []
            )
            masked = list(self.text)
            for entity in entities:
                start, end, _ = validate_span(self.text, entity, self.labels)
                masked[start:end] = "█" * (end - start)
            result = "".join(masked)
            self.release_delay_ms = 1000 * (time.perf_counter() - self.started)
            return result
        finally:
            self.close()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.text = self.pending = ""
            self.model.clear_session(self.session_id)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="allow the download of the model"
    )
    args = parser.parse_args()
    model = load_or_exit(
        "streaming", args.download, lambda: load_gliner("streaming", args.download)
    )
    if not callable(getattr(model, "clear_session", None)):
        raise RuntimeError("loaded checkpoint does not support streaming sessions")
    with BufferedPII(model, ["person", "email address"]) as session:
        for chunk in ["Contact Jane", " Doe at jane", ".doe@example.com."]:
            assert session.push(chunk) == ""
        print(session.finish())
        print(
            f"Release delay: {session.release_delay_ms:.1f} ms; includes entire input duration"
        )


if __name__ == "__main__":
    main()
