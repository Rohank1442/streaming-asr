"""Read Windows process CPU time and resident memory without a sampling subprocess."""

import ctypes as ct
from ctypes import wintypes as wt


class _MemoryCounters(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("page_fault_count", wt.DWORD),
        ("peak_working_set_size", ct.c_size_t),
        ("working_set_size", ct.c_size_t),
        ("peak_paged_pool", ct.c_size_t),
        ("paged_pool", ct.c_size_t),
        ("peak_nonpaged_pool", ct.c_size_t),
        ("nonpaged_pool", ct.c_size_t),
        ("pagefile_usage", ct.c_size_t),
        ("peak_pagefile_usage", ct.c_size_t),
    ]


class WindowsProcess:
    def __init__(self, pid: int, *, can_terminate: bool = False) -> None:
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        open_process = kernel.OpenProcess
        open_process.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        open_process.restype = wt.HANDLE
        access = 0x0400 | 0x0010  # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
        if can_terminate:
            access |= 0x0001  # PROCESS_TERMINATE
        self._handle = open_process(access, False, pid)
        if not self._handle:
            raise ct.WinError(ct.get_last_error())
        self._close = kernel.CloseHandle
        self._close.argtypes = (wt.HANDLE,)
        self._times = kernel.GetProcessTimes
        self._times.argtypes = (wt.HANDLE, *(ct.POINTER(wt.FILETIME),) * 4)
        self._memory = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        self._memory.argtypes = (wt.HANDLE, ct.POINTER(_MemoryCounters), wt.DWORD)
        self._terminate = kernel.TerminateProcess
        self._terminate.argtypes = (wt.HANDLE, wt.UINT)
        self._exit_code = kernel.GetExitCodeProcess
        self._exit_code.argtypes = (wt.HANDLE, ct.POINTER(wt.DWORD))

    def close(self) -> None:
        self._close(self._handle)

    def terminate(self) -> None:
        if self._terminate(self._handle, 0):
            return
        error = ct.get_last_error()
        code = wt.DWORD()
        if not self._exit_code(self._handle, ct.byref(code)) or code.value == 259:  # STILL_ACTIVE
            raise ct.WinError(error)

    def sample(self) -> tuple[float, int]:
        """Return cumulative CPU seconds and current working set bytes."""
        created, exited, kernel, user = (wt.FILETIME() for _ in range(4))
        if not self._times(
            self._handle, ct.byref(created), ct.byref(exited), ct.byref(kernel), ct.byref(user)
        ):
            raise ct.WinError(ct.get_last_error())
        memory = _MemoryCounters()
        memory.cb = ct.sizeof(memory)
        if not self._memory(self._handle, ct.byref(memory), memory.cb):
            raise ct.WinError(ct.get_last_error())
        ticks = sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in (kernel, user))
        return ticks / 10_000_000, memory.working_set_size

    def memory_snapshot(self) -> dict[str, int]:
        """Return Windows working-set/commit counters; page faults include soft faults."""
        memory = _MemoryCounters()
        memory.cb = ct.sizeof(memory)
        if not self._memory(self._handle, ct.byref(memory), memory.cb):
            raise ct.WinError(ct.get_last_error())
        return {
            "working_set_bytes": memory.working_set_size,
            "peak_working_set_bytes": memory.peak_working_set_size,
            "page_fault_count": memory.page_fault_count,
            "commit_bytes": memory.pagefile_usage,
            "peak_commit_bytes": memory.peak_pagefile_usage,
        }


def installed_memory_bytes() -> int | None:
    memory = ct.c_ulonglong()
    query = ct.WinDLL("kernel32", use_last_error=True).GetPhysicallyInstalledSystemMemory
    query.argtypes = (ct.POINTER(ct.c_ulonglong),)
    return memory.value * 1_024 if query(ct.byref(memory)) else None


class _MemoryStatus(ct.Structure):
    _fields_ = [
        ("length", wt.DWORD),
        ("load", wt.DWORD),
        ("total_physical", ct.c_ulonglong),
        ("available_physical", ct.c_ulonglong),
        ("total_pagefile", ct.c_ulonglong),
        ("available_pagefile", ct.c_ulonglong),
        ("total_virtual", ct.c_ulonglong),
        ("available_virtual", ct.c_ulonglong),
        ("available_extended_virtual", ct.c_ulonglong),
    ]


def system_visible_memory_bytes() -> int | None:
    memory = _MemoryStatus()
    memory.length = ct.sizeof(memory)
    query = ct.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = (ct.POINTER(_MemoryStatus),)
    return memory.total_physical if query(ct.byref(memory)) else None


def available_system_memory_bytes() -> int:
    """Return available physical RAM for an isolated diagnostic admission check."""
    memory = _MemoryStatus()
    memory.length = ct.sizeof(memory)
    query = ct.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = (ct.POINTER(_MemoryStatus),)
    if not query(ct.byref(memory)):
        raise ct.WinError(ct.get_last_error())
    return memory.available_physical
