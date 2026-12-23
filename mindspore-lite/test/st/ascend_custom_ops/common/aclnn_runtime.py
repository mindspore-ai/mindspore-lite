#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Single-operator ACL runtime for the Ascend custom-operator unit cases.

Calls the operator through the CANN aclnn interface directly (no MindSpore,
no MindSpore Lite, no torch):

    aclInit -> aclrtSetDevice -> aclrtMalloc/H2D -> aclCreateTensor
    -> aclnn<Op>GetWorkspaceSize -> aclnn<Op> -> sync -> D2H

Public API (used by the ``test_*.py`` case modules of each SoC directory):

    rt = AclnnRuntime(vendor_dir, device_id)
    x1 = rt.tensor(np_array, fmt=FORMAT_ND, name="x1")     # device input
    y = rt.out(shape, np.float16, fmt=FORMAT_ND, name="y")  # device output
    rt.run_case(BaseCase(...))                                # func + acc + perf
    rt.close()

Reporting format (stable, one record per line, ``key=value``):

    [FUNC] op=<Op> case=<name> shape=<...> status=PASS|FAIL [detail=...]
    [ACC]  op=<Op> case=<name> metric=<m> value=<v> tol=<t> status=PASS|FAIL
    [PERF] op=<Op> case=<name> shape=<...> min_us=<f> median_us=<f>
           avg_us=<f> iters=<n> workspace=<bytes>

Perf is reported only, never asserted: the authoritative kernel timing is
msprof ``Task Duration(us)``; the numbers here are stream-event elapsed time
(host launch overhead excluded, inter-launch gap included).
"""
import ctypes
import os
import platform
import statistics
import sys

import numpy as np

try:  # bf16 tensors (numpy has no native bfloat16 dtype)
    import ml_dtypes

    BF16 = ml_dtypes.bfloat16
except ImportError:  # pragma: no cover - fp16/int8 SoC suites do not need it
    BF16 = None

# ---------------------------------------------------------------- constants
ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT8 = 2
ACL_INT32 = 3
ACL_UINT8 = 4
ACL_INT64 = 9
ACL_UINT64 = 10
ACL_FLOAT32 = ACL_FLOAT
ACL_BOOL = 12
ACL_BF16 = 27

ACL_FORMAT_ND = 2
ACL_FORMAT_NC1HWC0 = 3
ACL_FORMAT_FRACTAL_NZ = 29  # ACL_FORMAT_FRACTAL_NZ

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


# ------------------------------------------------------------------- NZ I/O
def nd2nz(arr, fractal_cols):
    """Pack the last two dims [rows, cols] of ``arr`` into FRACTAL_NZ.

    fp16/fp32: [..., cols/16, rows/16, 16(row), 16(col)]  (512 B fractals)
    int8     : [..., cols/32, rows/16, 16(row), 32(col)]  (512 B fractals)
    Leading dims stay outermost (one NZ block per leading index).
    """
    arr = np.ascontiguousarray(arr)
    rows, cols = arr.shape[-2], arr.shape[-1]
    fr = 16
    # NZ storage pads rows to 16 and cols to the fractal width with zeros; the
    # logical (origin) shape keeps the unpadded extent.
    pad_r = (-rows) % fr
    pad_c = (-cols) % fractal_cols
    if pad_r or pad_c:
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, pad_r), (0, pad_c)])
        rows, cols = arr.shape[-2], arr.shape[-1]
    lead = arr.shape[:-2]
    x = arr.reshape(-1, rows, cols)
    out = np.empty((x.shape[0], cols // fractal_cols, rows // fr, fr, fractal_cols),
                   dtype=arr.dtype)
    for blk_idx in range(x.shape[0]):
        for jc in range(cols // fractal_cols):
            tile = x[blk_idx, :, jc * fractal_cols:(jc + 1) * fractal_cols]
            out[blk_idx, jc] = tile.reshape(rows // fr, fr, fractal_cols)
    return out.reshape(lead + (int(np.prod(out.shape[1:])),))


def nz2nd(nz, rows, cols, fractal_cols, dtype):
    """Inverse of :func:`nd2nz` for a single leading block."""
    n1 = (cols + fractal_cols - 1) // fractal_cols
    m1t = (rows + 15) // 16
    flat = np.asarray(nz).reshape(-1).view(dtype)
    padded = np.empty((m1t * 16, n1 * fractal_cols), dtype=dtype)
    for jc in range(n1):
        for mi in range(m1t):
            blk = flat[(jc * m1t + mi) * 16 * fractal_cols:
                       (jc * m1t + mi + 1) * 16 * fractal_cols]
            padded[mi * 16:(mi + 1) * 16,
                   jc * fractal_cols:(jc + 1) * fractal_cols] = blk.reshape(16, fractal_cols)
    return padded[:rows, :cols]


# ------------------------------------------------------------- NC1HWC0 I/O
def pack_nc1hwc0(arr):
    """Pack logical NCHW [N, C, H, W] into NC1HWC0 [N, C/16, H, W, 16]."""
    arr = np.ascontiguousarray(arr)
    if arr.ndim != 4:
        raise ValueError(f"NC1HWC0 expects rank-4 NCHW, got {arr.shape}")
    n, c, h, w = arr.shape
    if c % 16:
        raise ValueError(f"NC1HWC0 channel {c} is not a multiple of 16")
    return arr.reshape(n, c // 16, 16, h, w).transpose(0, 1, 3, 4, 2).copy()


def unpack_nc1hwc0(storage, channels=None):
    """Inverse of :func:`pack_nc1hwc0` for one output tensor."""
    storage = np.asarray(storage)
    if storage.ndim != 5 or storage.shape[-1] != 16:
        raise ValueError(f"bad NC1HWC0 storage shape {storage.shape}")
    n, c1, h, w, _ = storage.shape
    out = storage.transpose(0, 1, 4, 2, 3).reshape(n, c1 * 16, h, w)
    return out if channels is None else out[:, :channels]


# ---------------------------------------------------------------- runtime
class DevTensor:
    """Device buffer + aclTensor handle.

    ``arr`` is the host buffer actually copied to the device (for NZ tensors
    that is the packed flat storage). ``view_shape`` is the logical shape the
    operator sees (OriginShape) and ``storage_shape`` the physical one
    (StorageShape) -- they differ only for FRACTAL_NZ.
    """

    def __init__(self, runtime, arr, dtype_enum, fmt, name,
                 view_shape=None, storage_shape=None):
        self.rt = runtime
        self.name = name
        self.host = np.ascontiguousarray(arr)
        self.flat_shape = tuple(self.host.shape)
        self.view_shape = tuple(view_shape if view_shape is not None
                                else self.host.shape)
        self.storage_shape = tuple(storage_shape if storage_shape is not None
                                   else self.view_shape)
        self.dtype_enum = dtype_enum
        self.fmt = fmt
        self.nbytes = max(1, self.host.nbytes)
        self.ptr = ctypes.c_void_p()
        self.rt.check_ret(runtime.acl.aclrtMalloc(
            ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes),
            ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")
        if self.host.nbytes:
            self.rt.check_ret(runtime.acl.aclrtMemcpy(
                self.ptr, ctypes.c_size_t(self.nbytes),
                self.host.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(self.nbytes), ACL_MEMCPY_HOST_TO_DEVICE), "H2D")
        vd = (ctypes.c_int64 * len(self.view_shape))(*self.view_shape)
        sd = (ctypes.c_int64 * len(self.storage_shape))(*self.storage_shape)
        self.tensor = runtime.nnop.aclCreateTensor(
            vd, len(self.view_shape), dtype_enum, None, 0, fmt,
            sd, len(self.storage_shape), self.ptr)
        if not self.tensor:
            raise RuntimeError(f"aclCreateTensor({name}) returned NULL")

    def read(self, dtype):
        out = np.empty(self.flat_shape, dtype=dtype)
        if out.nbytes:
            self.rt.check_ret(self.rt.acl.aclrtMemcpy(
                out.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(out.nbytes),
                self.ptr, ctypes.c_size_t(out.nbytes),
                ACL_MEMCPY_DEVICE_TO_HOST), "D2H")
        return out

    def free(self):
        if self.tensor:
            self.rt.nnop.aclDestroyTensor(self.tensor)
            self.tensor = None
        if self.ptr:
            self.rt.acl.aclrtFree(self.ptr)
            self.ptr = None


class BaseCase:
    """One operator scenario.

    name   : unique scenario name (also used in the report lines)
    op     : aclnn op name, e.g. "FusedAddRmsNormSmoothQuant"
    args   : positional aclnn arguments (DevTensor / int / float / str / None)
    outs   : output DevTensors (must be objects also present in ``args``)
    shape  : human readable shape string for the PERF line
    check  : callable(dict[name -> np.ndarray]) -> dict[metric -> (value, ok)]
             ``ok`` may be a bool or a (lo, hi) range to print as tolerance.
    """

    def __init__(self, name, op, args, outs, shape, check, decode=None,
                 repeat_check=True, expect_error=False, stress=0,
                 stress_fn=None, stress_rotate=None, seed=None, refs=None,
                 query_only=False):
        self.name = name
        self.op = op
        self.args = args
        self.outs = outs
        self.shape = shape
        self.check = check
        self.decode = decode or {}
        # Stability gate: a second fresh launch must reproduce the first one
        # bit-exactly. Ops with in-place state (stateRef) pass False.
        self.repeat_check = repeat_check
        # Rejection cases: tiling must refuse the shape, so an error from
        # GetWorkspaceSize/execute is the PASS condition.
        self.expect_error = expect_error
        # Metadata-only rejection cases stop after workspace query so a broken
        # guard can never launch a kernel on oversized declared shapes.
        if query_only and not expect_error:
            raise ValueError("query_only requires expect_error=True")
        self.query_only = query_only
        # Optional soak: extra launches after the accuracy run, each compared
        # bit-exactly with the first (catches intermittent/racy kernels).
        self.stress = int(stress)
        # For ops with in-place state (stateRef) the caller supplies a hook
        # that restores the inputs and returns one clean launch's outputs; the
        # soak then compares those runs against each other.
        self.stress_fn = stress_fn
        # Optional soak input rotation for read-only-input cases:
        # (every, set_inputs).  Active only when an external --stress raises
        # runs above the per-case floor, so the default CI soak keeps the
        # original seed salt.  Every `every` launches, set_inputs(variant)
        # loads a new input data variant onto the existing device tensors;
        # the first launch under each variant is the bit-exact baseline.
        # set_inputs(-1) restores the original inputs after the soak.
        if stress_rotate is not None:
            if not isinstance(stress_rotate, (tuple, list)) or \
                    len(stress_rotate) != 2:
                raise ValueError("stress_rotate must be (every, set_inputs)")
            every, set_inputs = stress_rotate
            if int(every) < 2:
                raise ValueError(
                    f"stress_rotate interval must be >= 2, got {every}")
            if not callable(set_inputs):
                raise TypeError("stress_rotate set_inputs must be callable")
            if not repeat_check or stress_fn is not None:
                raise ValueError(
                    "stress_rotate requires repeat_check without stress_fn")
            stress_rotate = (int(every), set_inputs)
        self.stress_rotate = stress_rotate
        # Seed this case's data was generated from (with the run's seed salt);
        # printed and dumped on failure for exact reproduction.
        self.seed = seed
        # Optional golden arrays by output name, dumped on failure.
        self.refs = refs
        self.result = None
        self.median_us = None


class AclnnRuntime:
    """ACL runtime: device, stream, tensor and executor lifecycle."""
    def __init__(self, vendor_dir, device_id=0, iters=50, warmup=10,
                 stress_runs=0, verbose=True):
        if int(iters) < 1:
            raise ValueError(f"iters must be >= 1, got {iters}")
        if int(stress_runs) < 0:
            raise ValueError(f"stress_runs must be >= 0, got {stress_runs}")
        self.vendor = os.path.abspath(vendor_dir)
        self.device_id = device_id
        self.iters = iters
        self.warmup = warmup
        self.stress_runs = stress_runs
        self.verbose = verbose
        cann = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
        if not cann:
            raise RuntimeError("ASCEND_HOME_PATH is not set (source CANN set_env.sh first)")
        self.cann = cann
        # The vendor must be visible to the op master before aclInit.
        cur = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
        if self.vendor not in cur.split(":"):
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = \
                self.vendor + (":" + cur if cur else "")

        # Load the custom op_proto.so BEFORE libnnopbase.so / aclInit so its
        # static OpDef AddConfig("ascend310p") registration is already in the
        # register registry when nnopbase resolves the executor. Without this,
        # aclnn<Op>GetWorkspaceSize reports EZ1009 "SoC version ascend310p
        # verification failed" and "Check nnopExecutor != nullptr failed".
        arch = "aarch64" if platform.machine() in ("aarch64", "arm64") else "x86_64"
        self.op_proto_so = os.path.join(self.vendor, "op_proto", "lib", "linux",
                                        arch, "libcust_opsproto_rt2.0.so")
        self.op_proto = None
        if os.path.isfile(self.op_proto_so):
            self.op_proto = ctypes.CDLL(self.op_proto_so, mode=ctypes.RTLD_GLOBAL)
        if self.verbose:
            print(f"# op_proto: {self.op_proto_so} "
                  f"loaded={self.op_proto is not None}")

        self.acl = ctypes.CDLL(f"{cann}/lib64/libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        self.nnop = ctypes.CDLL(f"{cann}/lib64/libnnopbase.so", mode=ctypes.RTLD_GLOBAL)
        self.oplib = ctypes.CDLL(f"{self.vendor}/op_api/lib/libcust_opapi.so",
                                mode=ctypes.RTLD_GLOBAL)
        self.acl.aclGetRecentErrMsg.restype = ctypes.c_char_p
        self._decl()
        self.check_ret(self.acl.aclInit(None), "aclInit")
        self.check_ret(self.acl.aclrtSetDevice(device_id), f"aclrtSetDevice({device_id})")
        self.stream = ctypes.c_void_p()
        self.check_ret(self.acl.aclrtCreateStream(ctypes.byref(self.stream)), "CreateStream")
        self._tensors = []

    # ------------------------------------------------------------- bindings
    def _decl(self):
        """Declare ctypes signatures for the ACL/nnop entry points."""
        acl = self.acl
        acl.aclInit.argtypes = [ctypes.c_char_p]
        acl.aclFinalize.argtypes = []
        acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
        acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        acl.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
        acl.aclrtSynchronizeStream.argtypes = [ctypes.c_void_p]
        acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                  ctypes.c_int]
        acl.aclrtFree.argtypes = [ctypes.c_void_p]
        acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
        acl.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        acl.aclrtDestroyEvent.argtypes = [ctypes.c_void_p]
        acl.aclrtRecordEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        acl.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        acl.aclrtEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float),
                                            ctypes.c_void_p, ctypes.c_void_p]
        nnop = self.nnop
        nnop.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p]
        nnop.aclCreateTensor.restype = ctypes.c_void_p
        nnop.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        nnop.aclCreateIntArray.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64]
        nnop.aclCreateIntArray.restype = ctypes.c_void_p
        nnop.aclDestroyIntArray.argtypes = [ctypes.c_void_p]
        # aclnn executors are one-shot unless marked repeatable; several custom
        # ops (e.g. ChunkGatedDeltaRule) fault when the handle is relaunched.
        nnop.aclDestroyAclOpExecutor.argtypes = [ctypes.c_void_p]

    def check_ret(self, ret, what):
        if ret != 0:
            msg = self.acl.aclGetRecentErrMsg()
            msg = msg.decode() if isinstance(msg, bytes) else msg
            raise RuntimeError(f"{what} failed: ret={ret} msg={msg}")

    # ------------------------------------------------------------- factories
    def tensor(self, arr, fmt=ACL_FORMAT_ND, name="in",
               view_shape=None, storage_shape=None):
        tensor = DevTensor(self, arr, _dtype_enum(np.asarray(arr).dtype), fmt, name,
                           view_shape, storage_shape)
        self._tensors.append(tensor)
        return tensor

    def out(self, shape, dtype, fmt=ACL_FORMAT_ND, name="out",
            storage_shape=None):
        tensor = DevTensor(self, np.zeros(storage_shape or shape, dtype=dtype),
                           _dtype_enum(np.dtype(dtype)), fmt, name,
                           view_shape=shape, storage_shape=storage_shape)
        self._tensors.append(tensor)
        return tensor

    def tensor_meta(self, shape, dtype, fmt=ACL_FORMAT_ND, name="in",
                    fractal_cols=None, storage_shape=None):
        """Descriptor-only tensor for query-only rejection cases.

        Declares ``shape`` to aclnn while backing it with a single element of
        host/device storage, so overflow-boundary shapes can reach tiling
        without gigabyte allocations. FRACTAL_NZ / NC1HWC0 descriptors derive
        their storage shape unless ``storage_shape`` is given explicitly.
        Callers must set ``query_only=True`` on the case because the backing
        buffer is never sized for a kernel launch.
        """
        logical = tuple(shape)
        if storage_shape is not None:
            storage = tuple(storage_shape)
        elif fmt == ACL_FORMAT_FRACTAL_NZ:
            if fractal_cols is None:
                raise ValueError("fractal_cols is required for NZ tensors")
            storage = self.nz_storage_shape(logical, fractal_cols)
        elif fmt == ACL_FORMAT_NC1HWC0:
            storage = self.nc1hwc0_storage_shape(logical)
        else:
            storage = logical
        arr = np.zeros(1, dtype=dtype)
        return self.tensor(arr, fmt, name, view_shape=logical,
                           storage_shape=storage)

    # ------------------------------------------------------------- NZ helpers
    @staticmethod
    def nz_storage_shape(logical_shape, fractal_cols):
        """[..., rows, cols] -> [..., cols/fc, rows/16, 16, fc]."""
        rows, cols = logical_shape[-2], logical_shape[-1]
        m1t = (rows + 15) // 16
        n1 = (cols + fractal_cols - 1) // fractal_cols
        return tuple(logical_shape[:-2]) + (n1, m1t, 16, fractal_cols)

    def tensor_nz(self, arr, fractal_cols=16, name="in"):
        """Input tensor registered FRACTAL_NZ from a logical ND array."""
        arr = np.asarray(arr)
        packed = nd2nz(arr, fractal_cols)
        return self.tensor(packed, ACL_FORMAT_FRACTAL_NZ, name,
                           view_shape=arr.shape,
                           storage_shape=self.nz_storage_shape(arr.shape,
                                                               fractal_cols))

    def out_nz(self, logical_shape, dtype, fractal_cols=16, name="out"):
        """Output tensor registered FRACTAL_NZ (storage allocated, view = logical)."""
        storage = self.nz_storage_shape(logical_shape, fractal_cols)
        return self.out(logical_shape, dtype, ACL_FORMAT_FRACTAL_NZ, name,
                        storage_shape=storage)

    # ------------------------------------------------- NC1HWC0 helpers
    @staticmethod
    def nc1hwc0_storage_shape(logical_shape):
        """[N, C, H, W] -> [N, C/16, H, W, 16] (C must be a multiple of 16)."""
        logical_shape = tuple(int(v) for v in logical_shape)
        if len(logical_shape) != 4:
            raise ValueError(f"NC1HWC0 expects rank-4 NCHW, got {logical_shape}")
        n, c, h, w = logical_shape
        if c % 16:
            raise ValueError(f"NC1HWC0 channel {c} is not a multiple of 16")
        return (n, c // 16, h, w, 16)

    def tensor_nc1hwc0(self, arr, name="in"):
        """Input tensor registered NC1HWC0 from a logical NCHW array."""
        arr = np.asarray(arr)
        packed = pack_nc1hwc0(arr)
        return self.tensor(packed, ACL_FORMAT_NC1HWC0, name,
                           view_shape=arr.shape,
                           storage_shape=self.nc1hwc0_storage_shape(arr.shape))

    def out_nc1hwc0(self, logical_shape, dtype, name="out"):
        """Output tensor registered NC1HWC0 (view NCHW, storage 5D)."""
        storage = self.nc1hwc0_storage_shape(logical_shape)
        return self.out(logical_shape, dtype, ACL_FORMAT_NC1HWC0, name,
                        storage_shape=storage)

    def int_array(self, values):
        vals = [int(v) for v in values]
        buf = (ctypes.c_int64 * len(vals))(*vals)
        handle = self.nnop.aclCreateIntArray(buf, len(vals))
        if not handle:
            raise RuntimeError("aclCreateIntArray returned NULL")
        self.__dict__.setdefault("_int_arrays", []).append(handle)
        return ctypes.c_void_p(handle)

    # ------------------------------------------------------------- execution
    def _resolve(self, op):
        fn_ws = getattr(self.oplib, f"aclnn{op}GetWorkspaceSize")
        fn = getattr(self.oplib, f"aclnn{op}")
        return fn_ws, fn

    def _build_executor(self, op, args):
        """Query workspace size and build the one-shot aclnn executor."""
        fn_ws, _ = self._resolve(op)
        ctypes_args = []
        argtypes = []
        for v in args:
            if isinstance(v, DevTensor):
                argtypes.append(ctypes.c_void_p)
                ctypes_args.append(ctypes.c_void_p(v.tensor))
            elif v is None:
                argtypes.append(ctypes.c_void_p)
                ctypes_args.append(None)
            elif isinstance(v, int):
                argtypes.append(ctypes.c_int64)
                ctypes_args.append(ctypes.c_int64(v))
            elif isinstance(v, float):
                argtypes.append(ctypes.c_double)
                ctypes_args.append(ctypes.c_double(v))
            elif isinstance(v, (str, bytes)):
                argtypes.append(ctypes.c_char_p)
                ctypes_args.append(v.encode() if isinstance(v, str) else v)
            elif isinstance(v, ctypes.c_void_p):
                argtypes.append(ctypes.c_void_p)
                ctypes_args.append(v)
            else:
                raise TypeError(f"unsupported aclnn argument: {type(v)}")
        ws = ctypes.c_uint64(0)
        ex = ctypes.c_void_p(0)
        fn_ws.argtypes = argtypes + [ctypes.POINTER(ctypes.c_uint64),
                                     ctypes.POINTER(ctypes.c_void_p)]
        fn_ws.restype = ctypes.c_int
        self.check_ret(fn_ws(*ctypes_args, ctypes.byref(ws), ctypes.byref(ex)),
                    f"aclnn{op}GetWorkspaceSize")
        wsp = ctypes.c_void_p()
        if ws.value:
            self.check_ret(self.acl.aclrtMalloc(ctypes.byref(wsp), ws.value,
                                             ACL_MEM_MALLOC_HUGE_FIRST), "ws malloc")
        return ws.value, wsp, ex

    def _launch(self, op, ws_size, wsp, ex):
        _, fn = self._resolve(op)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
                       ctypes.c_void_p]
        fn.restype = ctypes.c_int
        self.check_ret(fn(wsp, ws_size, ex, self.stream), f"aclnn{op}")
        self.check_ret(self.acl.aclrtSynchronizeStream(self.stream), "SynchronizeStream")

    def _release(self, wsp, ex):
        if ex:
            self.nnop.aclDestroyAclOpExecutor(ex)
        if wsp:
            self.acl.aclrtFree(wsp)

    def execute(self, op, args):
        """One fresh executor per launch (aclnn executors are one-shot)."""
        ws_size, wsp, ex = self._build_executor(op, args)
        try:
            self._launch(op, ws_size, wsp, ex)
        finally:
            self._release(wsp, ex)
        return ws_size

    def _query_workspace(self, op, args):
        """Build and release the executor without launching the kernel."""
        ws_size, wsp, ex = self._build_executor(op, args)
        self._release(wsp, ex)
        return ws_size

    def bench(self, op, args):
        """Stream-event timing; executor build/free stays outside the window."""
        for _ in range(self.warmup):
            self.execute(op, args)
        ev0 = ctypes.c_void_p()
        ev1 = ctypes.c_void_p()
        self.check_ret(self.acl.aclrtCreateEvent(ctypes.byref(ev0)), "CreateEvent")
        self.check_ret(self.acl.aclrtCreateEvent(ctypes.byref(ev1)), "CreateEvent")
        times = []
        ws_size = 0
        try:
            for _ in range(self.iters):
                ws_size, wsp, ex = self._build_executor(op, args)
                try:
                    self.check_ret(self.acl.aclrtRecordEvent(ev0, self.stream),
                                "RecordEvent")
                    _, fn = self._resolve(op)
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                   ctypes.c_void_p, ctypes.c_void_p]
                    fn.restype = ctypes.c_int
                    self.check_ret(fn(wsp, ws_size, ex, self.stream), f"aclnn{op}",
                                )
                    self.check_ret(self.acl.aclrtRecordEvent(ev1, self.stream),
                                "RecordEvent")
                    # stream-ordered sync: measure only this launch
                    self.check_ret(self.acl.aclrtSynchronizeEvent(ev1), "SyncEvent")
                finally:
                    self._release(wsp, ex)
                ms = ctypes.c_float(0.0)
                self.check_ret(self.acl.aclrtEventElapsedTime(ctypes.byref(ms), ev0, ev1),
                            "EventElapsedTime")
                times.append(ms.value * 1000.0)
        finally:
            self.acl.aclrtDestroyEvent(ev0)
            self.acl.aclrtDestroyEvent(ev1)
        return {
            "min_us": min(times),
            "median_us": statistics.median(times),
            "avg_us": sum(times) / len(times),
            "iters": len(times),
        }

    def _dump_outputs(self, case, dump_dir):
        """Archive every output of ``case`` for cross-vendor bit-exact A/B."""
        try:
            os.makedirs(dump_dir, exist_ok=True)
            data = {f"decoded_{name}": arr
                    for name, arr in decode_outputs(case).items()}
            for idx, tensor in enumerate(case.outs):
                data[f"raw_{idx}_{tensor.name}"] = _raw(tensor, case)
            fname = f"{case.op}__{case.name}.npz".replace("/", "_")
            np.savez(os.path.join(dump_dir, fname), **data)
        except Exception as exc:  # dumping must never fail the case
            print(f"[DUMP] op={case.op} case={case.name} "
                  f"status=SKIP detail={exc}")

    def _dump_determinism(self, case, first, second):
        """Archive both launches of a non-deterministic case (opt-in).

        Enabled with ``CUSTOM_OPS_DET_DUMP=<dir>``. Prints, per output, how
        many bytes differ and the flat index range of the difference so a
        padding-only mismatch is immediately distinguishable from a real race.
        """
        path = os.environ.get("CUSTOM_OPS_DET_DUMP", "")
        if not path:
            return
        try:
            os.makedirs(path, exist_ok=True)
            data = {}
            for idx, (prev, curr) in enumerate(zip(first, second)):
                data[f"first_{idx}"] = prev
                data[f"second_{idx}"] = curr
                a = np.asanyarray(prev).ravel()
                b = np.asanyarray(curr).ravel()
                if a.shape == b.shape and a.dtype == b.dtype:
                    diff = np.flatnonzero(a.view(np.uint8) != b.view(np.uint8)) \
                        if a.dtype.itemsize else np.flatnonzero(a != b)
                    nbytes = int(diff.size)
                    lo = int(diff.min()) if nbytes else -1
                    hi = int(diff.max()) if nbytes else -1
                    print(f"[DET] op={case.op} case={case.name} out={idx} "
                          f"n_diff_bytes={nbytes} first={lo} last={hi} "
                          f"len={a.size} dtype={a.dtype}")
            fname = f"{case.op}__{case.name}__det.npz".replace("/", "_")
            np.savez(os.path.join(path, fname), **data)
            print(f"[DET] file={os.path.join(path, fname)}")
        except Exception as exc:  # diagnostics must never fail the case
            print(f"[DET] op={case.op} case={case.name} dump_failed={exc}")

    # ------------------------------------------------------------- reporting
    def _repeat_check(self, case, tag):
        """Launch twice and require bit-exact outputs; return (first, pass)."""
        first = [_raw(tensor, case) for tensor in case.outs]
        self.execute(case.op, case.args)
        second = [_raw(tensor, case) for tensor in case.outs]
        stable = all(_same(prev, curr) for prev, curr in zip(first, second))
        worst = 0.0
        for prev, curr in zip(first, second):
            if prev.dtype.kind in "fiub" and prev.size:
                worst = max(worst, float(np.abs(prev.astype(np.float64)
                                                 - curr.astype(np.float64)).max()))
        print(f"[ACC] {tag} metric=determinism_bit_exact value={int(stable)} "
              f"tol=exact status={'PASS' if stable else 'FAIL'}")
        if not stable:
            self._dump_determinism(case, first, second)
        return first, stable

    def _soak(self, case, first, runs):
        """Repeat launches bit-exactly; rotate inputs only for extended stress."""
        mism = 0
        rotate = case.stress_rotate
        rotate_every = rotate[0] if rotate is not None else 0
        set_inputs = (rotate[1] if rotate is not None and
                      self.stress_runs > case.stress else None)
        variant = 0
        for idx in range(runs):
            if set_inputs is not None and idx > 0 and \
                    idx % rotate_every == 0:
                variant += 1
                set_inputs(variant)
                self.execute(case.op, case.args)
                first = [_raw(tensor, case) for tensor in case.outs]
                continue
            self.execute(case.op, case.args)
            cur = [_raw(tensor, case) for tensor in case.outs]
            mism += sum(0 if _same(prev, curr) else 1
                        for prev, curr in zip(first, cur))
        if set_inputs is not None:
            set_inputs(-1)
            self.execute(case.op, case.args)
        return mism

    def _soak_stress_fn(self, case, runs):
        """Repeat the in-place stress hook and count mismatched tensors."""
        first = case.stress_fn()
        mism = 0
        for _ in range(runs):
            cur = case.stress_fn()
            mism += sum(0 if _same(prev, curr) else 1
                        for prev, curr in zip(first, cur))
        return mism

    def run_case(self, case):
        """Run one case: functional, determinism, perf, accuracy; return pass."""
        tag = f"op={case.op} case={case.name} shape={case.shape}"
        ws_size = 0
        try:
            if case.query_only:
                ws_size = self._query_workspace(case.op, case.args)
            else:
                ws_size = self.execute(case.op, case.args)
        except Exception as exc:
            # Only a rejection raised by GetWorkspaceSize (tiling/op-def
            # validation) honours expect_error; a fault at any later stage
            # (launch/sync/memcpy) is a real failure even for rejection cases.
            if case.expect_error and "GetWorkspaceSize" in str(exc):
                reason = str(exc).splitlines()[0][:120].replace(" ", "_")
                print(f"[FUNC] {tag} status=PASS detail=rejected:{reason}")
                case.result = True
                return True
            print(f"[FUNC] {tag} status=FAIL detail={exc}")
            case.result = False
            return False
        if case.expect_error:
            print(f"[FUNC] {tag} status=FAIL detail=accepted-but-should-be-rejected")
            case.result = False
            return False
        print(f"[FUNC] {tag} status=PASS")

        # Opt-in output archive for bit-exact A/B between two vendors: dump the
        # decoded and the raw output buffers right after the first launch.
        dump_dir = os.environ.get("CUSTOM_OPS_DUMP_DIR", "")
        if dump_dir:
            self._dump_outputs(case, dump_dir)

        ok = True
        if case.repeat_check:
            first, stable = self._repeat_check(case, tag)
            ok = ok and stable
            # Soak: extra launches, each compared bit-exactly with the first.
            # This is the gate that catches intermittent (racy) kernels.  A
            # per-case floor (case.stress) cannot suppress a larger external
            # --stress; callers can always raise it.
            runs = max(case.stress, self.stress_runs)
            if runs:
                mism = self._soak(case, first, runs)
                ok = ok and (mism == 0)
                print(f"[ACC] {tag} metric=stress_runs value={runs} "
                      f"tol=mismatch==0 status={'PASS' if ok else 'FAIL'}"
                      f"  # mismatched_tensors={mism}")
        elif case.stress_fn is not None and \
                max(case.stress, self.stress_runs):
            # In-place-state ops: the hook restores the inputs before each
            # launch, so the runs are comparable.
            runs = max(case.stress, self.stress_runs)
            mism = self._soak_stress_fn(case, runs)
            ok = ok and (mism == 0)
            print(f"[ACC] {tag} metric=stress_runs value={runs} "
                  f"tol=mismatch==0 status={'PASS' if ok else 'FAIL'}"
                  f"  # mismatched_tensors={mism}")

        perf = self.bench(case.op, case.args)
        case.median_us = perf["median_us"]
        print(f"[PERF] {tag} min_us={perf['min_us']:.3f} "
              f"median_us={perf['median_us']:.3f} avg_us={perf['avg_us']:.3f} "
              f"iters={perf['iters']} workspace={ws_size}")

        try:
            decoded = decode_outputs(case)
            for metric, res in case.check(decoded).items():
                if len(res) == 3:                      # (value, ok, tol_str)
                    value, passed, tol = res[0], bool(res[1]), str(res[2])
                else:                                  # (value, ok) / (value, (lo,hi,ok))
                    value, verdict = res
                    if isinstance(verdict, tuple):
                        tol = f"[{verdict[0]},{verdict[1]}]"
                        passed = bool(verdict[2])
                    else:
                        tol = "judged"
                        passed = bool(verdict)
                status = "PASS" if passed else "FAIL"
                print(f"[ACC] {tag} metric={metric} value={_fmt(value)} "
                      f"tol={tol} status={status}")
                ok = ok and passed
        except Exception as exc:
            print(f"[ACC] {tag} metric=check value=error tol=n/a status=FAIL "
                  f"detail={exc}")
            ok = False
        case.result = ok
        return ok

    def close(self):
        """Release tensors, executors, stream and finalize the ACL device."""
        for tensor in self._tensors:
            try:
                tensor.free()
            except Exception:
                pass
        for handle in self.__dict__.get("_int_arrays", []):
            try:
                self.nnop.aclDestroyIntArray(handle)
            except Exception:
                pass
        if self.stream:
            self.acl.aclrtDestroyStream(self.stream)
            self.stream = None
        self.acl.aclrtResetDevice(self.device_id)
        self.acl.aclFinalize()


def _raw(tensor, case):
    """Read an output with its decode dtype but without the NZ transform."""
    spec = case.decode.get(tensor.name)
    dtype = spec[0] if isinstance(spec, tuple) else (
        spec if spec is not None else _np_dtype(tensor.dtype_enum))
    return tensor.read(dtype)


def _same(left, right):
    """Bit-exact equality (NaN == NaN, -0.0 != +0.0): compares raw bytes."""
    left = np.asanyarray(left)
    right = np.asanyarray(right)
    return left.dtype == right.dtype and left.shape == right.shape and \
        left.tobytes() == right.tobytes()


def decode_outputs(case):
    """Read a case's outputs back with its decode specs (shared by the
    accuracy check and the failure dump)."""
    decoded = {}
    for tensor in case.outs:
        spec = case.decode.get(tensor.name, _np_dtype(tensor.dtype_enum))
        if isinstance(spec, tuple):
            dtype, fn = spec
            decoded[tensor.name] = fn(tensor.read(dtype))
        else:
            decoded[tensor.name] = tensor.read(spec)
    return decoded


def _dtype_enum(dt):
    dt = np.dtype(dt)
    if BF16 is not None and dt == np.dtype(BF16):
        return ACL_BF16
    return {np.float32: ACL_FLOAT, np.float16: ACL_FLOAT16, np.int8: ACL_INT8,
            np.int32: ACL_INT32, np.uint8: ACL_UINT8, np.int64: ACL_INT64,
            np.uint64: ACL_UINT64, np.bool_: ACL_BOOL}[dt.type]


def _np_dtype(enum):
    if enum == ACL_BF16 and BF16 is not None:
        return np.dtype(BF16)
    return {ACL_FLOAT: np.float32, ACL_FLOAT16: np.float16, ACL_INT8: np.int8,
            ACL_INT32: np.int32, ACL_UINT8: np.uint8, ACL_INT64: np.int64,
            ACL_UINT64: np.uint64, ACL_BOOL: np.bool_}[enum]


def _fmt(v):
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def add_args(parser):
    """Add the shared runtime CLI arguments to ``parser``."""
    parser.add_argument("--vendor", default=os.environ.get("MSLITE_CUSTOM_OPP"),
                        help="mslite_custom_ops vendor dir (or MSLITE_CUSTOM_OPP)")
    parser.add_argument("--device", type=int,
                        default=int(os.environ.get("DEVICE_ID", "0")))
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--stress", type=int, default=0,
                        help="extra launches per case, each compared bit-exactly "
                             "with the first (intermittent/racy kernel gate)")
    return parser


def exit_hard(code):
    """Executor keeps tensor handles; skip Python finalizers (double free)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
