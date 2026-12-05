"""Read current process RSS using small OS queries; never inspect another process.

The runtime samples this off-loop. Linux uses procfs; Windows queries its own
pseudo-handle. Unsupported/failed queries return None rather than fabricated RSS.
"""

import ctypes as ct
import os
from pathlib import Path


# Return current resident bytes on supported platforms without a new native package dependency.
def resident_bytes() -> int | None:
    try:
        if os.name == "nt":
            from ctypes import wintypes as wt

            # Match PROCESS_MEMORY_COUNTERS' pointer-sized fields on 32/64-bit Windows.
            class MemoryCounters(ct.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("faults", wt.DWORD),
                    *[
                        (name, ct.c_size_t)
                        for name in (
                            "peak_working_set",
                            "working_set",
                            "peak_paged_pool",
                            "paged_pool",
                            "peak_nonpaged_pool",
                            "nonpaged_pool",
                            "pagefile",
                            "peak_pagefile",
                        )
                    ],
                ]

            kernel = ct.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wt.HANDLE
            query = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            query.argtypes = (wt.HANDLE, ct.POINTER(MemoryCounters), wt.DWORD)
            query.restype = wt.BOOL
            counters = MemoryCounters()
            counters.cb = ct.sizeof(counters)
            if query(kernel.GetCurrentProcess(), ct.byref(counters), counters.cb):
                return int(counters.working_set)
        elif Path("/proc/self/statm").is_file():
            return int(Path("/proc/self/statm").read_text().split()[1]) * getattr(os, "sysconf")(
                "SC_PAGE_SIZE"
            )
    except (OSError, ValueError, IndexError):
        pass
    return None
