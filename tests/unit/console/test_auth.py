"""Console login: password hashing, signed sessions and the failure throttle."""

from console.auth import (
    Throttle,
    hash_password,
    session_valid,
    sign_session,
    verify_password,
)

SECRET = b"s" * 32


def test_password_round_trip_and_rejections():
    stored = hash_password("correct horse battery")
    assert verify_password("correct horse battery", stored)
    assert not verify_password("correct horse batterx", stored)
    assert not verify_password("anything", "not-a-hash")
    assert not verify_password("anything", "md5$00$00")


def test_hash_is_salted():
    assert hash_password("same password here") != hash_password("same password here")


def test_session_valid_within_its_age_only():
    token = sign_session(SECRET, 1000.0)
    assert session_valid(SECRET, token, now=1000.0, max_age=60)
    assert session_valid(SECRET, token, now=1060.0, max_age=60)
    assert not session_valid(SECRET, token, now=1061.0, max_age=60)
    assert not session_valid(SECRET, token, now=999.0, max_age=60)


def test_session_rejects_tampering_and_other_secrets():
    token = sign_session(SECRET, 1000.0)
    mac = token.split(".")[1]
    assert not session_valid(SECRET, f"2000.{mac}", now=2000.0, max_age=60)
    assert not session_valid(b"t" * 32, token, now=1000.0, max_age=60)
    assert not session_valid(SECRET, None, now=1000.0, max_age=60)
    assert not session_valid(SECRET, "garbage", now=1000.0, max_age=60)


def test_throttle_blocks_after_the_limit_and_recovers():
    now = [0.0]
    throttle = Throttle(limit=3, window=60.0, clock=lambda: now[0])
    for _ in range(3):
        assert not throttle.blocked()
        throttle.failed()
    assert throttle.blocked()
    now[0] = 61.0
    assert not throttle.blocked()


def test_success_clears_the_failures():
    throttle = Throttle(limit=2, window=60.0, clock=lambda: 0.0)
    throttle.failed()
    throttle.succeeded()
    throttle.failed()
    assert not throttle.blocked()
