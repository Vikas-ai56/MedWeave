"""Constants and the outage switch shared by the artifact tests."""

ELIGIBLE = ("hospital-a", "hospital-b", "hospital-c", "hospital-d")
AWS_REGION = {
    "hospital-a": "ap-south-1",
    "hospital-b": "ap-southeast-1",
    "hospital-c": "ap-northeast-1",
    "hospital-d": "ap-southeast-2",
    "witness-w": "ap-northeast-2",
}


class Outage:
    """A destination that can be taken down: every call then fails as an unreachable region would."""

    def __init__(self, store) -> None:
        self.store, self.hospital, self.down = store, store.hospital, False

    def location(self) -> str:
        return self.store.location()

    def _gate(self) -> None:
        if self.down:
            raise ConnectionError(f"{self.hospital} is unreachable")

    def put_if_absent(self, key, data):
        self._gate()
        return self.store.put_if_absent(key, data)

    def get(self, key):
        self._gate()
        return self.store.get(key)

    def list(self, prefix):
        self._gate()
        return self.store.list(prefix)

    def delete(self, key):
        self._gate()
        return self.store.delete(key)
