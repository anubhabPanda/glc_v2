"""POST /v1/transcribe — STT through the voice routing layer."""

from __future__ import annotations

import base64
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from glc.voice.stt import STTError, transcribe

router = APIRouter()

# Maximum input size limits
MAX_AUDIO_B64_LENGTH = 20_000_000  # ~15MB base64 = ~11MB audio (~1 hour at 24kbps)
MAX_MIME_LENGTH = 50  # Reasonable MIME type length


class TranscribeRequest(BaseModel):
    audio_b64: str = Field(..., max_length=MAX_AUDIO_B64_LENGTH)
    mime: str = Field(default="audio/wav", max_length=MAX_MIME_LENGTH)
    agent: str | None = None
    prefer: Literal["default", "local", "streaming"] = "default"

    @field_validator("audio_b64")
    @classmethod
    def validate_base64_size(cls, v: str) -> str:
        """Validate base64 and check decoded size doesn't exceed limit."""
        if not v:
            raise ValueError("audio_b64 cannot be empty")

        # Estimate decoded size (base64 is ~4/3 of original)
        estimated_decoded_size = len(v) * 3 // 4
        max_decoded_size = 15_000_000  # 15MB decoded audio limit

        if estimated_decoded_size > max_decoded_size:
            raise ValueError(
                f"audio_b64 decodes to ~{estimated_decoded_size:,} bytes, "
                f"exceeds limit of {max_decoded_size:,} bytes (~15MB)"
            )

        return v


class TranscribeResponse(BaseModel):
    text: str
    language: str
    duration_ms: int
    provider: str
    cost_usd: float = Field(default=0.0)


@router.post("/v1/transcribe", response_model=TranscribeResponse)
async def transcribe_route(req: TranscribeRequest):
    try:
        audio = base64.b64decode(req.audio_b64)
    except Exception as e:
        raise HTTPException(400, f"audio_b64 is not valid base64: {e}") from e
    try:
        r = await transcribe(audio, req.mime, prefer=req.prefer)
    except STTError as e:
        if req.prefer == "streaming":
            raise HTTPException(400, str(e)) from e
        raise HTTPException(e.status or 502, str(e)) from e
    return TranscribeResponse(
        text=r.text,
        language=r.language,
        duration_ms=r.duration_ms,
        provider=r.provider,
        cost_usd=r.cost_usd,
    )
