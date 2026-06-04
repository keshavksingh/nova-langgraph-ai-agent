"""Cached gRPC channel/stub factory — extracted from server.py."""

import threading

import protos.memory_service_pb2_grpc as memory_pb2_grpc
import protos.llm_service_pb2_grpc as llm_pb2_grpc
import protos.tool_service_pb2_grpc as tool_pb2_grpc
import protos.recommendation_service_pb2_grpc as rec_pb2_grpc

from shared.config import Config
from shared.resilience import create_grpc_channel

_channel_cache = {}
_channel_lock = threading.Lock()


def _get_cached_channel(addr):
    """Return a cached gRPC channel for the given address, creating one if needed."""
    if addr in _channel_cache:
        return _channel_cache[addr]
    with _channel_lock:
        # Double-check after acquiring lock
        if addr not in _channel_cache:
            _channel_cache[addr] = create_grpc_channel(addr)
        return _channel_cache[addr]


def get_memory_stub():
    channel = _get_cached_channel(Config.MEMORY_SERVICE_ADDR)
    return memory_pb2_grpc.MemoryServiceStub(channel)


def get_llm_stub():
    channel = _get_cached_channel(Config.LLM_SERVICE_ADDR)
    return llm_pb2_grpc.LLMServiceStub(channel)


def get_tool_stub():
    channel = _get_cached_channel(Config.TOOL_SERVICE_ADDR)
    return tool_pb2_grpc.ToolServiceStub(channel)


def get_rec_stub():
    channel = _get_cached_channel(Config.RECOMMENDATION_SERVICE_ADDR)
    return rec_pb2_grpc.RecommendationServiceStub(channel)
