"""Tests for the Jev tier-classifier router."""

from __future__ import annotations

from openjarvis.core.registry import ModelRegistry, RouterPolicyRegistry
from openjarvis.core.types import ModelSpec
from openjarvis.learning.routing.jev import JevRouter, ensure_registered
from openjarvis.learning.routing.router import build_routing_context


def _register_models() -> None:
    for key, params in (("small", 3.0), ("large", 70.0)):
        ModelRegistry.register_value(
            key,
            ModelSpec(
                model_id=key,
                name=key.title(),
                parameter_count_b=params,
                context_length=4096,
            ),
        )


class TestJevRouter:
    def test_simple_query_routes_to_small_model(self) -> None:
        _register_models()
        router = JevRouter(available_models=["small", "large"])
        ctx = build_routing_context("Hi, what time is it?")
        assert ctx.metadata["complexity_tier"] in ("trivial", "simple")
        assert router.select_model(ctx) == "small"

    def test_complex_reasoning_routes_to_large_model(self) -> None:
        _register_models()
        router = JevRouter(available_models=["small", "large"])
        ctx = build_routing_context(
            "Please explain step by step how the process of photosynthesis "
            "works in plants and compare the trade-offs involved"
        )
        assert router.select_model(ctx) == "large"

    def test_registers_as_jev(self) -> None:
        ensure_registered()
        assert RouterPolicyRegistry.contains("jev")
        assert RouterPolicyRegistry.get("jev") is JevRouter
