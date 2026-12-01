"""gRPC routing for the versioned recognition messages."""

from collections.abc import AsyncIterator, Awaitable, Callable

import grpc

from asr_contracts.v1 import recognition_pb2 as pb

_SERVICE = pb.DESCRIPTOR.services_by_name["RecognitionWorker"]
_METHOD = _SERVICE.methods_by_name["Recognize"]

RecognitionHandler = Callable[
    [AsyncIterator[pb.RecognizeRequest], grpc.aio.ServicerContext],
    AsyncIterator[pb.RecognizeEvent] | Awaitable[None],
]


def register_recognition_handler(server: grpc.aio.Server, handler: RecognitionHandler) -> None:
    method = grpc.stream_stream_rpc_method_handler(
        handler,
        request_deserializer=pb.RecognizeRequest.FromString,
        response_serializer=pb.RecognizeEvent.SerializeToString,
    )
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(_SERVICE.full_name, {_METHOD.name: method}),)
    )


def recognition_rpc(channel: grpc.aio.Channel) -> grpc.aio.StreamStreamMultiCallable:
    return channel.stream_stream(
        f"/{_SERVICE.full_name}/{_METHOD.name}",
        request_serializer=pb.RecognizeRequest.SerializeToString,
        response_deserializer=pb.RecognizeEvent.FromString,
    )
