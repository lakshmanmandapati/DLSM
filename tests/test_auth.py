"""Unit tests for password hashing and username normalization."""

import pytest

from document_agent.auth import hash_password, normalize_username, verify_password


def test_passwords_use_argon2id_and_are_verified_without_plaintext_storage() -> None:
    password = "correct horse battery staple"
    password_hash = hash_password(password)

    assert password_hash.startswith("$argon2id$")
    assert password_hash != password
    assert verify_password(password_hash, password)
    assert not verify_password(password_hash, "incorrect password")


def test_malformed_password_hash_does_not_authenticate() -> None:
    assert not verify_password("not-an-argon2-hash", "any password")


def test_usernames_are_normalized_and_restricted() -> None:
    assert normalize_username("  Example.User_7  ") == "example.user_7"

    with pytest.raises(ValueError, match="Username must be"):
        normalize_username("invalid name")
