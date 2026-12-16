"""Shared prompt and guideline helpers for the full-duplex voice user simulator."""

from tau2.utils import DATA_DIR

GLOBAL_USER_SIM_GUIDELINES_DIR = DATA_DIR / "tau2" / "user_simulator"
GLOBAL_USER_SIM_GUIDELINES_PATH_VOICE = (
    GLOBAL_USER_SIM_GUIDELINES_DIR / "simulation_guidelines_voice.md"
)
GLOBAL_USER_SIM_GUIDELINES_PATH_VOICE_TOOLS = (
    GLOBAL_USER_SIM_GUIDELINES_DIR / "simulation_guidelines_voice_tools.md"
)


def get_global_user_sim_guidelines_voice(use_tools: bool = False) -> str:
    """Return the global guidelines for the full-duplex voice user simulator."""
    path = (
        GLOBAL_USER_SIM_GUIDELINES_PATH_VOICE_TOOLS
        if use_tools
        else GLOBAL_USER_SIM_GUIDELINES_PATH_VOICE
    )
    return path.read_text()


SYSTEM_PROMPT = """
{global_user_sim_guidelines_with_persona}

<scenario>
{instructions}
</scenario>
""".strip()
