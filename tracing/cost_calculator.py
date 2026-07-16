from config import PRICING


class CostCalculator:
    """
    Converts raw token counts into USD cost estimates.
    Pricing is read from config.PRICING so it can be updated in one place.
    """

    @staticmethod
    def calculate(model: str, input_tokens: int, output_tokens: int) -> float:
        """
        Returns estimated cost in USD for a single LLM call.

        Args:
            model:         Model identifier matching a key in config.PRICING
            input_tokens:  Number of prompt/input tokens consumed
            output_tokens: Number of completion/output tokens generated

        Returns:
            Cost in USD (float, rounded to 6 decimal places)
        """
        pricing = PRICING.get(model)
        if not pricing:
            # Unknown model — return 0 rather than crashing
            return 0.0

        input_cost  = (input_tokens  / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        return round(input_cost + output_cost, 6)

    @staticmethod
    def format_usd(amount: float) -> str:
        """Returns a human-readable cost string, e.g. '$0.0042'."""
        return f"${amount:.4f}"

    @staticmethod
    def accumulate(
        existing_input: int,
        existing_output: int,
        existing_cost: float,
        new_input: int,
        new_output: int,
        new_cost: float,
    ) -> tuple[int, int, float]:
        """
        Merges token/cost totals from a new LLM call into running state totals.

        Returns:
            (total_input_tokens, total_output_tokens, total_cost_usd)
        """
        return (
            existing_input  + new_input,
            existing_output + new_output,
            round(existing_cost + new_cost, 6),
        )
