"""Pricing configuration and cost estimation (Day 6). Standard library only.

All rates live in a JSON file (default config/pricing.json, or the file named by the
PRICING_FILE environment variable); nothing is hardcoded in the services.

File format (see docs/PRICING.md):
  {"currency": "USD", "models": [
      {"profile": "standard", "provider": "openai", "model": "gpt-4o",
       "input_per_million": 2.5, "output_per_million": 10.0, "note": "...", "source": "..."} ]}
`profile` (default "standard") lets one file hold alternatives such as "free_tier"; choose with
PRICING_PROFILE or load_pricing(profile=...).

Matching: a (provider, model) entry matches the exact model name, or - when a provider returns
a dated variant such as "gpt-4o-2024-08-06" - the LONGEST entry whose model name is a prefix of
it. Unknown models are never guessed: the estimate has status "no_pricing" and no cost.

Everything here is an ESTIMATE from configured per-token prices; it is not an invoice.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

DEFAULT_PRICING_FILE = Path(__file__).resolve().parent.parent / "config" / "pricing.json"
DEFAULT_PROFILE = "standard"
TOKENS_PER_UNIT = 1_000_000

STATUS_PRICED = "priced"        # both input and output cost computed
STATUS_PARTIAL = "partial"      # only one of input/output tokens was reported
STATUS_NO_USAGE = "no_usage"    # the provider reported no tokens, so no cost can be computed
STATUS_NO_PRICING = "no_pricing"  # no price configured for this provider/model


class PricingConfigError(Exception):
    """The pricing file is missing, unreadable or invalid."""


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    model: str
    input_per_million: float
    output_per_million: float
    note: Optional[str] = None
    source: Optional[str] = None


@dataclass(frozen=True)
class CostEstimate:
    status: str
    currency: Optional[str] = None
    input_cost: Optional[float] = None
    output_cost: Optional[float] = None
    total_cost: Optional[float] = None
    price: Optional[ModelPrice] = None


@dataclass
class PricingTable:
    currency: str = "USD"
    profile: str = DEFAULT_PROFILE
    notice: Optional[str] = None
    source_path: Optional[str] = None
    problem: Optional[str] = None  # set when the table could not be loaded (it is then empty)
    prices: Dict[Tuple[str, str], ModelPrice] = field(default_factory=dict)

    # ------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], profile: str = DEFAULT_PROFILE, source_path: Optional[str] = None) -> "PricingTable":
        if not isinstance(data, Mapping) or not isinstance(data.get("models"), list):
            raise PricingConfigError("Pricing data must be an object with a 'models' list.")
        currency = str(data.get("currency") or "").strip()
        if not currency:
            raise PricingConfigError("Pricing data needs a 'currency' (for example USD).")
        table = cls(currency=currency, profile=profile, notice=data.get("_NOTICE") or data.get("notice"), source_path=source_path)
        for index, entry in enumerate(data["models"], start=1):
            if not isinstance(entry, Mapping):
                raise PricingConfigError(f"Pricing entry {index} must be an object.")
            if str(entry.get("profile", DEFAULT_PROFILE)) != profile:
                continue
            provider = str(entry.get("provider", "")).strip().casefold()
            model = str(entry.get("model", "")).strip().casefold()
            if not provider or not model:
                raise PricingConfigError(f"Pricing entry {index} needs 'provider' and 'model'.")
            prices = []
            for key in ("input_per_million", "output_per_million"):
                value = entry.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise PricingConfigError(f"Pricing entry {index} ({provider}/{model}): '{key}' must be a number >= 0.")
                prices.append(float(value))
            table.prices[(provider, model)] = ModelPrice(
                provider, model, prices[0], prices[1], entry.get("note"), entry.get("source")
            )
        return table

    @classmethod
    def from_file(cls, path: "str | Path", profile: str = DEFAULT_PROFILE) -> "PricingTable":
        file_path = Path(path)
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise PricingConfigError(f"Pricing file not found: {file_path}") from exc
        except (OSError, ValueError) as exc:
            raise PricingConfigError(f"Could not read pricing file {file_path}: {exc}") from exc
        return cls.from_dict(data, profile, str(file_path))

    # ------------------------------------------------------------- lookup
    def lookup(self, provider: Optional[str], model: Optional[str]) -> Optional[ModelPrice]:
        """Exact match, else the longest prefix match (same provider if given)."""
        if not model:
            return None
        wanted_model = model.strip().casefold()
        wanted_provider = provider.strip().casefold() if provider else None
        candidates = [
            price for (prov, name), price in self.prices.items()
            if (wanted_provider is None or prov == wanted_provider) and wanted_model.startswith(name)
        ]
        if not candidates:
            return None
        best = max(len(p.model) for p in candidates)
        top = [p for p in candidates if len(p.model) == best]
        if len({p.provider for p in top}) > 1:  # same model name under two providers and no provider given
            return None
        return top[0]

    # ----------------------------------------------------------- estimate
    def estimate(
        self,
        provider: Optional[str],
        model: Optional[str],
        input_tokens: Optional[int],
        output_tokens: Optional[int],
    ) -> CostEstimate:
        """Cost of one call from its token counts (separately for input and output)."""
        if input_tokens is None and output_tokens is None:
            return CostEstimate(STATUS_NO_USAGE, self.currency)
        price = self.lookup(provider, model)
        if price is None:
            return CostEstimate(STATUS_NO_PRICING, self.currency)
        input_cost = input_tokens / TOKENS_PER_UNIT * price.input_per_million if input_tokens is not None else None
        output_cost = output_tokens / TOKENS_PER_UNIT * price.output_per_million if output_tokens is not None else None
        known = [c for c in (input_cost, output_cost) if c is not None]
        status = STATUS_PRICED if len(known) == 2 else STATUS_PARTIAL
        return CostEstimate(status, self.currency, input_cost, output_cost, sum(known), price)

    def describe(self) -> str:
        where = self.source_path or "(no file)"
        return f"{len(self.prices)} price(s), profile '{self.profile}', currency {self.currency}, from {where}"


def load_pricing(path: "str | Path | None" = None, profile: Optional[str] = None, env: Optional[Mapping[str, str]] = None) -> PricingTable:
    """Load the price table: explicit path > PRICING_FILE > config/pricing.json.

    The profile comes from the argument, else PRICING_PROFILE, else "standard".
    Raises PricingConfigError if the file is missing or invalid.
    """
    environ = os.environ if env is None else env
    chosen_path = path or environ.get("PRICING_FILE", "").strip() or DEFAULT_PRICING_FILE
    chosen_profile = profile or environ.get("PRICING_PROFILE", "").strip() or DEFAULT_PROFILE
    return PricingTable.from_file(chosen_path, chosen_profile)


def load_default_pricing(env: Optional[Mapping[str, str]] = None) -> PricingTable:
    """Like load_pricing(), but never raises: on a problem it returns an EMPTY table whose
    `problem` explains why (costs then show status 'no_pricing', and reports say so)."""
    try:
        return load_pricing(env=env)
    except PricingConfigError as exc:
        return PricingTable(problem=str(exc))
