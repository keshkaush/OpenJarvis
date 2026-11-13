"""Jev — the request-tier classifier that routes to the cheapest capable model.

``score_complexity`` (via :func:`build_routing_context`) already buckets every
request into trivial / simple / moderate / complex / very_complex, and the
inherited ``HeuristicRouter`` rules map the low tier to the smallest local model
and the code / reasoning / complex tiers to a larger one.  Jev is that policy
under a memorable name, so ``[learning.routing].policy = "jev"`` reads as the
gatekeeper intent: quick questions stay on a small, fast, cheap model.
"""

from __future__ import annotations

from openjarvis.core.registry import RouterPolicyRegistry
from openjarvis.learning.routing.router import HeuristicRouter


class JevRouter(HeuristicRouter):
    """Tier-classifying router (the "Jev" gate).

    Inherits ``HeuristicRouter`` selection verbatim; the distinct name is what
    chat and ask key off of, and the classified tier travels on the routing
    context's ``complexity_tier`` metadata (see :func:`build_routing_context`).
    """


def ensure_registered() -> None:
    """Register JevRouter if not already present."""
    if not RouterPolicyRegistry.contains("jev"):
        RouterPolicyRegistry.register_value("jev", JevRouter)


ensure_registered()


__all__ = ["JevRouter", "ensure_registered"]
