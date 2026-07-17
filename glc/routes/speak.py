"""POST /v1/speak — TTS through the voice routing layer."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from glc.voice.tts import TTSError, synthesize

router = APIRouter()

# Maximum input size limits
MAX_TEXT_LENGTH = 50_000  # 50K characters (~10-15 minutes of audio)
MAX_VOICE_ID_LENGTH = 100  # Reasonable voice ID length


class SpeakRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    voice_id: str | None = Field(default=None, max_length=MAX_VOICE_ID_LENGTH)
    agent: str | None = None
    prefer: Literal["default", "quality", "streaming", "realtime", "fallback"] = "default"


class SpeakResponse(BaseModel):
    audio_b64: str
    mime: str
    sample_rate: int
    provider: str
    cost_usd: float = 0.0


@router.post("/v1/speak", response_model=SpeakResponse)
async def speak_route(req: SpeakRequest):
    try:
        r = await synthesize(req.text, voice_id=req.voice_id, prefer=req.prefer)
    except TTSError as e:
        raise HTTPException(e.status or 502, str(e)) from e
    return SpeakResponse(
        audio_b64=r.audio_b64,
        mime=r.mime,
        sample_rate=r.sample_rate,
        provider=r.provider,
        cost_usd=r.cost_usd,
    )
