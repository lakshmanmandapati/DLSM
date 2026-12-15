# ruff: noqa: F811
"""Session behavior for the current single-account installation."""
from tests.test_api import API, account, client, pytestmark  # noqa: F401


async def test_reuse_ends_the_refresh_family(client, account):
    original = account["tokens"]["refresh_token"]
    rotated = await client.post(f"{API}/auth/refresh", json={"refresh_token": original})
    assert rotated.status_code == 200
    renewed = rotated.json()["refresh_token"]
    assert renewed != original
    assert (await client.post(f"{API}/auth/refresh", json={"refresh_token": original})).status_code == 401
    assert (await client.post(f"{API}/auth/refresh", json={"refresh_token": renewed})).status_code == 401


async def test_logout_revokes_only_its_own_session(client, account):
    login = await client.post(f"{API}/auth/login", data={"username": account["username"], "password": account["password"]})
    other = login.json()
    response = await client.post(f"{API}/auth/logout", headers=account["headers"],
                                 json={"refresh_token": account["tokens"]["refresh_token"]})
    assert response.status_code == 204
    assert (await client.get(f"{API}/users/me", headers=account["headers"])).status_code == 401
    rotated = await client.post(f"{API}/auth/refresh", json={"refresh_token": account["tokens"]["refresh_token"]})
    assert rotated.status_code == 401
    assert (await client.get(f"{API}/users/me", headers={"Authorization": f"Bearer {other['access_token']}"})).status_code == 200
    assert (await client.post(f"{API}/auth/refresh", json={"refresh_token": other["refresh_token"]})).status_code == 200
