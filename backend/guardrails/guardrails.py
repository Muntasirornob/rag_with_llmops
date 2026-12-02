from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig

from backend.logger import GLOBAL_LOGGER as log

CONFIG_DIR = Path(__file__).resolve().parent
REFUSAL = "I can't help with that request."


class SecurityChecker:
    """Input and output checks via NeMo Guardrails. The RAG chain generates the answer, not NeMo."""

    def __init__(self):
        self._rails = LLMRails(RailsConfig.from_path(str(CONFIG_DIR)))

    @staticmethod
    def _is_blocked(result) -> bool:
        # Assumes result.status contains "blocked" when a rail rejects. Verify against nemoguardrails 0.24.1.
        return "blocked" in str(getattr(result, "status", "")).lower()

    async def input_allowed(self, message: str) -> bool:
        result = await self._rails.check_async(messages=[{"role": "user", "content": message}])
        blocked = self._is_blocked(result)
        if blocked:
            log.warning("Input blocked by guardrails")
        return not blocked

    async def output_allowed(self, message: str, answer: str) -> bool:
        result = await self._rails.check_async(
            messages=[
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
        )
        blocked = self._is_blocked(result)
        if blocked:
            log.warning("Output blocked by guardrails")
        return not blocked
