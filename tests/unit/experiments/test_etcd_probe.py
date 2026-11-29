"""C1 etcd client probe: proto preparation, gateway decoding, and (opt-in) the live scenarios.

The live test needs a disposable etcd 3.6 binary and stubs from `protos.py`:

    MEDWEAVE_ETCD_BIN=<etcd> MEDWEAVE_ETCD_STUBS=.medweave_local/c1/stubs/py pytest tests/unit/experiments/test_etcd_probe.py
"""

import os
from pathlib import Path

import pytest

from experiments.distributed.etcd_probe import protos
from experiments.distributed.etcd_probe.gateway_route import (
    GatewayRoute,
    _watch_message,
)
from experiments.distributed.etcd_probe.routes import prefix_end

ANNOTATED = """syntax = "proto3";
package etcdserverpb;

import "gogoproto/gogo.proto";
import "etcd/api/mvccpb/kv.proto";
import "etcd/api/versionpb/version.proto";
import "google/api/annotations.proto";
import "protoc-gen-openapiv2/options/annotations.proto";

option go_package = "go.etcd.io/etcd/api/v3/etcdserverpb";
option (gogoproto.marshaler_all) = true;
option (grpc.gateway.protoc_gen_openapiv2.options.openapiv2_swagger) = {
  security_definitions: { security: { key: "ApiKey" value: { type: TYPE_API_KEY } } }
  security: { security_requirement: { key: "ApiKey" value: {} } }
};

// Range gets the keys in the range [key, range_end); option (fake) = 1;
service KV {
  rpc Range(RangeRequest) returns (RangeResponse) {
      option (google.api.http) = {
        post: "/v3/kv/range"
        body: "*"
    };
  }
}

message RangeRequest {
  option (versionpb.etcd_version_msg) = "3.0";
  /* a [block] comment */
  bytes key = 1 [(gogoproto.nullable) = false];
  int64 limit = 2 [deprecated = true, (versionpb.etcd_version_field) = "3.1"];
  string note = 3 [json_name = "n;o]te"];
}

enum SortOrder {
  option (gogoproto.goproto_enum_prefix) = false;
  NONE = 0;
  ASCEND = 1 [(versionpb.etcd_version_enum_value) = "3.5"];
}
"""


def test_go_only_options_and_imports_are_stripped_and_standard_ones_kept():
    stripped = protos.strip_go_options(ANNOTATED)
    for gone in ("gogoproto", "google/api", "openapiv2", "versionpb", "option (", "//", "/*", "security"):
        assert gone not in stripped
    assert 'import "etcd/api/mvccpb/kv.proto";' in stripped
    assert 'option go_package = "go.etcd.io/etcd/api/v3/etcdserverpb";' in stripped
    assert "rpc Range(RangeRequest) returns (RangeResponse) {" in stripped
    assert "bytes key = 1;" in stripped and "ASCEND = 1;" in stripped
    assert "int64 limit = 2 [deprecated = true];" in stripped
    assert 'string note = 3 [json_name = "n;o]te"];' in stripped  # brackets and semicolons inside strings


def test_stripped_annotated_proto_compiles(tmp_path):
    grpc_tools = pytest.importorskip("grpc_tools.protoc")
    (tmp_path / "etcd/api/mvccpb").mkdir(parents=True)
    (tmp_path / "etcd/api/mvccpb/kv.proto").write_text('syntax = "proto3";\npackage mvccpb;\n')
    (tmp_path / "rpc.proto").write_text(protos.strip_go_options(ANNOTATED) + "message RangeResponse {}\n")
    assert grpc_tools.main(["protoc", f"-I{tmp_path}", f"--python_out={tmp_path}", "rpc.proto"]) == 0


def test_a_source_that_does_not_match_its_pinned_digest_is_refused(tmp_path):
    source = next(iter(protos.PROTOS))
    (tmp_path / source).parent.mkdir(parents=True)
    (tmp_path / source).write_text("syntax = \"proto3\";\n")  # present, so nothing is downloaded
    with pytest.raises(ValueError, match="does not match the pinned"):
        protos.fetch(tmp_path)


def test_gateway_reads_omitted_zero_fields_as_false_and_zero(monkeypatch):
    route = GatewayRoute("127.0.0.1:1")
    monkeypatch.setattr(route, "call", lambda path, body, timeout=5.0: {"header": {"revision": "7"}})
    txn = route.fenced_put(b"/leader", 2, b"/protected", b"x")
    assert (txn.succeeded, txn.revision) == (False, 7)  # a failed comparison carries no `succeeded` key

    message = _watch_message({"header": {"revision": "9"}, "events": [{"kv": {"key": "L2s=", "mod_revision": "9"}}]})
    assert (message.created, message.canceled, message.compact_revision) == (False, False, 0)
    assert [(e.type, e.key, e.value, e.mod_revision) for e in message.events] == [("PUT", b"/k", b"", 9)]


def test_prefix_end_is_the_first_key_after_the_prefix():
    assert prefix_end(b"/medweave/watch/") == b"/medweave/watch0"


@pytest.mark.skipif(
    not (os.environ.get("MEDWEAVE_ETCD_BIN") and os.environ.get("MEDWEAVE_ETCD_STUBS")),
    reason="needs MEDWEAVE_ETCD_BIN (etcd 3.6) and MEDWEAVE_ETCD_STUBS (protos.py output)",
)
@pytest.mark.parametrize("route", ["grpc", "gateway"])
def test_live_stale_coordinator_and_watch_resume(route):
    from experiments.distributed.etcd_probe.__main__ import run_route

    result = run_route(route, Path(os.environ["MEDWEAVE_ETCD_BIN"]), Path(os.environ["MEDWEAVE_ETCD_STUBS"]))
    failed = {name: [c for c, ok in record["checks"].items() if not ok] for name, record in result["scenarios"].items()}
    assert failed == {"stale_coordinator_record": [], "stale_coordinator_campaign": [], "watch_resume": []}
