"""Shared test fixtures for isolated, offline provider state."""

import pytest

from document_agent.processing import llm_client, provider_quota


@pytest.fixture(autouse=True)
def isolate_provider(monkeypatch):
    monkeypatch.setattr(llm_client, "_QUOTA", provider_quota.ProviderQuota())
    for name, *_ in provider_quota._LIMITS:
        monkeypatch.delenv(f"GROQ_LOCAL_{name}", raising=False)

    def provider_requires_mock(**kwargs):
        raise AssertionError("Tests must mock the provider SDK.")

    monkeypatch.setattr(llm_client, "Groq", provider_requires_mock)
