"""Shared engine interfaces and result containers."""

from dataclasses import dataclass
from typing import Any, Iterator, Optional


@dataclass
class InferenceInfo:
    """Standardized info structure returned by engines."""

    language: str
    language_probability: float
    duration: float
    all_language_probs: Optional[list[tuple[str, float]]] = None


@dataclass
class SegmentWrapper:
    """Standardized segment structure yielded by engines."""

    start: float
    end: float
    text: str
    words: Optional[list[Any]] = None
    #: How ``words`` were timed, when the engine knows better than its type does: a NeMo engine
    #: sets "asr" on the words its own model timed (PARAKEET), and its Whisper companion's
    #: segments (DTW) carry none. See runtime/word_timing.
    word_timing: Optional[str] = None


class BaseASREngine:
    """Base interface for all ASR engines."""

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs: Any,
    ) -> tuple[Iterator[Any], Any]:
        """Run transcription and return (segments_iterator, info_object)."""
        raise NotImplementedError()

    def detect_language(self, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        """Identify the language of audio data without full transcription."""
        raise NotImplementedError()

    def unload(self) -> None:
        """Release underlying model resources from memory."""
