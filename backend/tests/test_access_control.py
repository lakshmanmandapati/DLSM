import jwt
import pytest
from pydantic import ValidationError

from app.core import security
from app.core.config import Settings, _DEFAULT_SECRET_KEY, settings


class TestPasswordPolicy:
    def test_a_good_password_has_no_problems(self):
        assert security.password_problems("correct horse battery") == []

    def test_too_short(self):
        problems = security.password_problems("short")
        assert problems == [f"Password must be at least {settings.PASSWORD_MIN_LENGTH} characters long."]

    def test_all_numeric(self):
        assert "numbers only" in " ".join(security.password_problems("12345678901234"))

    def test_every_problem_is_reported_at_once(self):
        assert len(security.password_problems("12345")) == 2

    def test_the_minimum_follows_the_setting(self, monkeypatch):
        monkeypatch.setattr(settings, "PASSWORD_MIN_LENGTH", 20)
        assert security.password_problems("a" * 19)
        assert not security.password_problems("a" * 20)


def test_a_token_hash_is_sha256_hex():
    token = security.create_refresh_token("user")
    hashed = security.hash_token(token)
    assert len(hashed) == 64 and token not in hashed
    assert hashed == security.hash_token(token)


class TestTokenIds:
    def _decode(self, token):
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])

    def test_every_access_token_has_a_unique_jti(self):
        a = self._decode(security.create_access_token("u"))
        b = self._decode(security.create_access_token("u"))
        assert a["jti"] != b["jti"]

    def test_refresh_tokens_are_unique_even_in_the_same_second(self):
        """The server stores refresh-token HASHES under a unique index; two"""
        assert security.create_refresh_token("u") != security.create_refresh_token("u")

    def test_iat_is_fractional(self):
        """Whole seconds would let a token minted in the same second as a"""
        iat = self._decode(security.create_access_token("u"))["iat"]
        assert isinstance(iat, float)


class TestSecretKeyGuard:
    def test_development_accepts_the_default(self):
        assert Settings(ENV="development", SECRET_KEY=_DEFAULT_SECRET_KEY)

    def test_production_refuses_the_committed_default(self):
        with pytest.raises(ValidationError, match="development default"):
            Settings(ENV="production", SECRET_KEY=_DEFAULT_SECRET_KEY)

    def test_production_refuses_a_short_key(self):
        with pytest.raises(ValidationError, match="at least 32"):
            Settings(ENV="production", SECRET_KEY="too-short")

    def test_production_accepts_a_strong_key(self):
        assert Settings(ENV="production", SECRET_KEY="x" * 64).ENV == "production"
