"""Request classes on the wire. A request that names no class is routine."""

from serving.contract import RequestClass
from serving.wire import inference_pb2 as pb

TO_WIRE = {
    RequestClass.URGENT: pb.CLASS_URGENT,
    RequestClass.ROUTINE: pb.CLASS_ROUTINE,
    RequestClass.BATCH: pb.CLASS_BATCH,
}
FROM_WIRE = {wire: request_class for request_class, wire in TO_WIRE.items()}


def to_wire(request_class: RequestClass) -> int:
    return TO_WIRE[request_class]


def from_wire(value: int) -> RequestClass:
    return FROM_WIRE.get(value, RequestClass.ROUTINE)
