"""Check the rendered PCM rather than trusting the FFmpeg exit code."""

import math
import wave

from audio.models.schemas import RedactedAudioRecord, RedactionSpan


def verified_silence(record: RedactedAudioRecord, spans: list[RedactionSpan]) -> bool:
    if not spans or record.span_count != len(spans):
        return False
    try:
        with wave.open(record.original_audio_path, "rb") as source, wave.open(record.redacted_audio_path, "rb") as wav:
            if wav.getparams()[:4] != source.getparams()[:4] or wav.getsampwidth() != 2:
                return False
            rate = wav.getframerate()
            for span in spans:
                start = math.floor(span.start_time * rate + .5)
                end = math.floor(span.end_time * rate + .5)
                if not 0 <= start < end <= wav.getnframes():
                    return False
                wav.setpos(start)
                while start < end:
                    count = min(end - start, rate)
                    if wav.readframes(count) != bytes(count * 2 * wav.getnchannels()):
                        return False
                    start += count
        return True
    except (OSError, EOFError, wave.Error, ValueError, OverflowError):
        return False
