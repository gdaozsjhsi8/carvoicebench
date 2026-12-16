"""Local interaction contracts and sanitized configuration evidence.

No simulator labels, API credentials or provider-specific invented wire fields.
"""

from copy import deepcopy
from typing import Any


def control_evidence_scope(phase: str) -> str:
    """A local action or expectation is not a provider acknowledgement."""
    return {
        "scheduled": "client_schedule",
        "sent": "client_send_completed",
        "confirmed": "provider_reported",
        "local_applied": "local_playback_only",
        "expected": "expected_not_confirmed",
    }.get(phase, "client_observation")


def session_settings_evidence(
    *,
    provider: str,
    model: str,
    sent: dict,
    confirmed: Any,
    input_sample_rate: int,
    output_sample_rate: int,
) -> dict:
    """Whitelist session settings; never retain instructions, tools or secrets.

    Configured model/PCM assumptions and server-reported fields are separate:
    session.updated alone does not confirm every requested field or capability.
    This object is local audit data, never an extra wire-protocol field.
    """
    paths = (
        "model",
        "voice",
        "modalities",
        "output_modalities",
        "input_audio_format",
        "output_audio_format",
        "input_audio_transcription.model",
        "input_audio_noise_reduction.type",
        "audio.input.format.type",
        "audio.input.format.rate",
        "audio.output.format.type",
        "audio.output.format.rate",
        "audio.output.voice",
        "audio.input.transcription.model",
        "audio.input.noise_reduction.type",
        "reasoning.effort",
        "audio.format.type",
        "audio.format.rate",
        "delegation.type",
        "delegation.responses.model",
        "delegation.responses.reasoning.effort",
    )

    def select(session: Any) -> dict:
        selected = {}
        for path in paths:
            value = session
            for part in path.split("."):
                if not isinstance(value, dict) or part not in value:
                    break
                value = value[part]
            else:
                if value is None or isinstance(value, (str, int, float, bool)):
                    selected[path] = value
                elif path in {"modalities", "output_modalities"} and isinstance(
                    value, list
                ):
                    selected[path] = [v for v in value if isinstance(v, str)]
        return selected

    reported = select(confirmed)
    return {
        "provider": provider,
        "configured_model": model,
        "client_sent": select(sent),
        "server_reported": reported,
        "confirmation": "fields_reported" if reported else "not_reported",
        "audio_transport_assumptions": {
            "encoding": "pcm_s16le",
            "channels": 1,
            "input_sample_rate": input_sample_rate,
            "output_sample_rate": output_sample_rate,
            "framework_sample_rate": 16000,
            "source": "client_implementation_not_server_confirmation",
        },
    }


def build_vad_config(provider: str, options: Any):
    """Validate a programmatic override without constructing an API client."""
    from importlib import import_module

    if options is None:
        return None
    if provider == "gpt-live":
        from tau2.voice.audio_native.gpt_live.provider import GPTLiveVADConfig
        return GPTLiveVADConfig.model_validate(
            options.model_dump() if hasattr(options, "model_dump") else options
        )
    if provider not in {"openai", "qwen", "doubao", "gemini"}:
        raise ValueError(f"VAD overrides are not supported for {provider}")
    values = options.model_dump() if hasattr(options, "model_dump") else dict(options)
    validate_vad_options(provider, values)
    names = {
        "openai": "OpenAIVADConfig",
        "qwen": "QwenVADConfig",
        "doubao": "DoubaoVADConfig",
        "gemini": "GeminiVADConfig",
    }
    module = import_module(f"tau2.voice.audio_native.{provider}.provider")
    return getattr(module, names[provider]).model_validate(values)


def validate_audio_only_evaluation(provider: str, config: Any) -> None:
    """Reject strategies needing privileged simulator turn boundaries.

    Apply at evaluation-agent construction, not when parsing historical
    configurations. Standalone provider clients can still use manual commits.
    """
    if provider == "gpt-live":
        build_vad_config(provider, config)
        return
    if provider not in {"openai", "qwen", "doubao", "gemini"}:
        return
    values = config.model_dump() if hasattr(config, "model_dump") else dict(config)
    validate_vad_options(provider, values)
    if values.get("mode") == "manual" or values.get("commit_on_user_turn_end"):
        raise ValueError(
            f"{provider} audio-only evaluation requires provider-side turn "
            "detection; manual mode and commit_on_user_turn_end expose "
            "simulator utterance boundaries and are not supported."
        )


def validate_vad_options(provider: str, options: dict[str, Any]) -> None:
    """Reject unsupported strategies before a session/task can be started."""
    allowed = {
        "openai": {
            "mode",
            "threshold",
            "prefix_padding_ms",
            "silence_duration_ms",
            "eagerness",
            "create_response",
            "interrupt_response",
        },
        "qwen": {
            "mode",
            "threshold",
            "prefix_padding_ms",
            "silence_duration_ms",
            "create_response",
        },
        "doubao": {"mode", "commit_on_user_turn_end"},
        "gemini": {"mode", "enable_input_transcription", "silence_duration_ms"},
    }
    if provider not in allowed:
        if options:
            raise ValueError(f"VAD overrides are not supported for {provider}")
        return
    unknown = set(options) - allowed[provider]
    if unknown:
        raise ValueError(f"Unsupported {provider} VAD options: {sorted(unknown)}")
    mode = options.get("mode", "automatic" if provider == "gemini" else "server_vad")
    modes = {"server_vad", "manual"}
    if provider == "openai":
        modes.add("semantic_vad")
    if provider == "doubao":
        modes = {"server_vad"}
    if provider == "gemini":
        modes = {"automatic"}
    if mode not in modes:
        raise ValueError(f"Unsupported {provider} VAD mode: {mode}")
    if provider == "openai" and mode != "manual":
        if options.get("interrupt_response", True) is not True:
            raise ValueError(
                "OpenAI full-duplex VAD requires interrupt_response=True; "
                "client-controlled cancellation is not implemented."
            )
    if provider == "qwen" and mode != "manual":
        if options.get("create_response", True) is not True:
            raise ValueError(
                "Qwen Server VAD owns user-turn responses; create_response=False "
                "is not a supported client-owned strategy. Use manual mode for "
                "client-controlled turns."
            )
    if provider == "openai" and mode != "manual":
        if options.get("create_response", False) is not False:
            raise ValueError(
                f"{provider} full-duplex uses client-owned response.create; "
                "create_response must be False."
            )


def config_evidence(requested: dict, effective: dict, confirmed: Any) -> dict:
    """Retain only turn-detection fields, never the full session/prompt/tools."""
    fields = {
        "type",
        "mode",
        "threshold",
        "prefix_padding_ms",
        "silence_duration_ms",
        "eagerness",
        "create_response",
        "interrupt_response",
        "commit_on_user_turn_end",
    }
    confirmed = (
        {key: deepcopy(value) for key, value in confirmed.items() if key in fields}
        if isinstance(confirmed, dict)
        else None
    )
    return {
        "requested": deepcopy(requested),
        "effective": deepcopy(effective),
        "server_confirmed": confirmed,
        "confirmation": "reported" if confirmed is not None else "not_reported",
    }
