"""Standalone streaming ASR worker and its supporting modules.

The package receives utterances over gRPC, schedules native Sherpa inference,
and returns partial and final transcripts.
"""
