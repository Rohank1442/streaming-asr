"""gRPC routing for the versioned recognition messages."""

from collections.abc import AsyncIterator, Awaitable, Callable

import grpc

from asr_contracts.v1 import recognition_pb2 as pb

_SERVICE = pb.DESCRIPTOR.services_by_name["RecognitionWorker"]
_RECOGNIZE = _SERVICE.methods_by_name["Recognize"]
_GET_STATUS = _SERVICE.methods_by_name["GetStatus"]

RecognitionHandler = Callable[
    [AsyncIterator[pb.RecognizeRequest], grpc.aio.ServicerContext],
    AsyncIterator[pb.RecognizeEvent] | Awaitable[None],
]
StatusHandler = Callable[
    [pb.GetStatusRequest, grpc.aio.ServicerContext], Awaitable[pb.GetStatusResponse]
]


def register_worker_handlers(
    server: grpc.aio.Server, recognize: RecognitionHandler, get_status: StatusHandler
) -> None:
    methods = {
        _RECOGNIZE.name: grpc.stream_stream_rpc_method_handler(
            recognize,
            request_deserializer=pb.RecognizeRequest.FromString,
            response_serializer=pb.RecognizeEvent.SerializeToString,
        ),
        _GET_STATUS.name: grpc.unary_unary_rpc_method_handler(
            get_status,
            request_deserializer=pb.GetStatusRequest.FromString,
            response_serializer=pb.GetStatusResponse.SerializeToString,
        ),
    }
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(_SERVICE.full_name, methods),)
    )


def recognition_rpc(channel: grpc.aio.Channel) -> grpc.aio.StreamStreamMultiCallable:
    return channel.stream_stream(
        f"/{_SERVICE.full_name}/{_RECOGNIZE.name}",
        request_serializer=pb.RecognizeRequest.SerializeToString,
        response_deserializer=pb.RecognizeEvent.FromString,
    )


def worker_status_rpc(channel: grpc.aio.Channel) -> grpc.aio.UnaryUnaryMultiCallable:
    return channel.unary_unary(
        f"/{_SERVICE.full_name}/{_GET_STATUS.name}",
        request_serializer=pb.GetStatusRequest.SerializeToString,
        response_deserializer=pb.GetStatusResponse.FromString,
    )
