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
"""
Profiler API for Ascend inference.

Collecting Ascend profiling data used to require a JSON file plus the
``[ascend_context] profiling_config_file`` option, and the capture window was implicitly bound to the lifetime
of a single model. ``Profiler`` talks to the CANN profiler library (``libmsprofiler.so``) directly, so a
capture window can be opened and closed explicitly from Python and cover an entire business flow, no matter
how many models or rounds it contains.
"""
from __future__ import absolute_import

__all__ = ['Profiler']

import atexit
import ctypes
import ctypes.util
import glob
import logging
import os
import threading

from mindspore_lite._checkparam import check_isinstance

_ACL_SUCCESS = 0
_PROFILER_LIB = "libmsprofiler.so"
_ARCH_DIRS = ("aarch64-linux", "x86_64-linux")

# dataTypeConfig bits passed to aclprofCreateConfig. They are ABI constants of AscendCL acl_prof.h and are not
# expected to change; keep them in sync with the CANN release in use.
_MASK_ACL_API = 0x0001
_MASK_TASK_TIME = 0x0002
_MASK_AICORE_METRICS = 0x0004
_MASK_AICPU = 0x0008
_MASK_L2CACHE = 0x0010
_MASK_HCCL_TRACE = 0x0020
_MASK_TRAINING_TRACE = 0x0040
_MASK_MSPROFTX = 0x0080
_MASK_RUNTIME_API = 0x0100
_MASK_TASK_TIME_L0 = 0x0800

# Public switch name -> dataTypeConfig bit, used by Profiler.set_mask().
_MASK_OPTIONS = {
    "acl_api": _MASK_ACL_API,
    "task_time": _MASK_TASK_TIME,
    "aicore_metrics": _MASK_AICORE_METRICS,
    "aicpu": _MASK_AICPU,
    "l2": _MASK_L2CACHE,
    "hccl": _MASK_HCCL_TRACE,
    "training_trace": _MASK_TRAINING_TRACE,
    "msproftx": _MASK_MSPROFTX,
    "runtime_api": _MASK_RUNTIME_API,
    "task_time_l0": _MASK_TASK_TIME_L0,
}

# profiler_level is a shorthand of the switches above, so that the common cases need no extra call.
_LEVEL_MASKS = {
    0: _MASK_ACL_API | _MASK_TASK_TIME,
    1: _MASK_ACL_API | _MASK_TASK_TIME | _MASK_AICORE_METRICS,
    2: _MASK_ACL_API | _MASK_TASK_TIME | _MASK_AICORE_METRICS | _MASK_RUNTIME_API,
    3: (_MASK_ACL_API | _MASK_TASK_TIME | _MASK_AICORE_METRICS | _MASK_RUNTIME_API | _MASK_L2CACHE |
        _MASK_AICPU | _MASK_MSPROFTX),
}

# aclprofAicoreMetrics values (acl_prof.h). "None" keeps AICore metric collection off, which is the same
# spelling as the "aic_metrics" field of the existing JSON schema.
_AIC_METRICS = {
    "ArithmeticUtilization": 0,
    "PipeUtilization": 1,
    "Memory": 2,
    "MemoryL0": 3,
    "ResourceConflictRatio": 4,
    "MemoryUB": 7,
    "None": 0xFFFFFFFF,
}

# One CANN profiling session per process. It is a process-wide resource, so a second live Profiler (or a
# Context that enabled profiling by JSON) cannot get its own session.
_SESSION_LOCK = threading.Lock()
_ACTIVE_SESSIONS = set()


def _reserve_session(profiler):
    """Mark `profiler` as the process-wide capture session."""
    with _SESSION_LOCK:
        if _ACTIVE_SESSIONS:
            raise RuntimeError("For Profiler, another profiling session is already running in this process. "
                               "Ascend profiling is a process-wide resource: stop the other Profiler first, and "
                               "remove [ascend_context] profiling_config_file from every Context before using the "
                               "Profiler object.")
        _ACTIVE_SESSIONS.add(id(profiler))


def _release_session(profiler):
    """Drop `profiler` from the process-wide capture session."""
    with _SESSION_LOCK:
        _ACTIVE_SESSIONS.discard(id(profiler))


def _candidate_libs():
    """Yield candidate paths of the CANN profiler library, most specific first."""
    homes = []
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        value = os.environ.get(key)
        if value:
            homes.append(value)
    custom = os.environ.get("ASCEND_CUSTOM_PATH")
    if custom:
        homes.append(os.path.join(custom, "latest"))
    for home in homes:
        for arch in _ARCH_DIRS:
            yield os.path.join(home, arch, "lib64", _PROFILER_LIB)
    located = ctypes.util.find_library("msprofiler")
    if located:
        yield located


def _declare_prototypes(lib):
    """Declare restype/argtypes of the aclprof* functions on a loaded CDLL."""
    lib.aclprofInit.restype = ctypes.c_int
    lib.aclprofInit.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.aclprofCreateConfig.restype = ctypes.c_void_p
    lib.aclprofCreateConfig.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_uint64]
    lib.aclprofStart.restype = ctypes.c_int
    lib.aclprofStart.argtypes = [ctypes.c_void_p]
    lib.aclprofStop.restype = ctypes.c_int
    lib.aclprofStop.argtypes = [ctypes.c_void_p]
    lib.aclprofDestroyConfig.restype = ctypes.c_int
    lib.aclprofDestroyConfig.argtypes = [ctypes.c_void_p]
    lib.aclprofFinalize.restype = ctypes.c_int
    lib.aclprofFinalize.argtypes = []


def _load_profiler_lib():
    """Load libmsprofiler.so and declare its prototypes, or raise RuntimeError."""
    tried = []
    for path in _candidate_libs():
        tried.append(path)
        if os.sep in path and not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        _declare_prototypes(lib)
        return lib
    raise RuntimeError("For Profiler, cannot load the CANN profiler library {} (tried: {}). Please source the "
                       "CANN environment that MindSpore Lite uses, for example "
                       "`export ASCEND_HOME_PATH=<cann>; source $ASCEND_HOME_PATH/set_env.sh`.".format(
                           _PROFILER_LIB, ", ".join(tried) if tried else "<none>"))


def _prepare_output(output):
    """Normalize the output directory and make sure it exists and is a directory."""
    real_path = os.path.realpath(output)
    try:
        os.makedirs(real_path, exist_ok=True)
    except OSError as exc:
        raise ValueError("For Profiler, output {} cannot be created: {}.".format(real_path, exc)) from exc
    if not os.path.isdir(real_path):
        raise ValueError("For Profiler, output {} is not a directory.".format(real_path))
    return real_path


def _default_device_ids():
    """Resolve the logical Ascend device IDs visible to the current process."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    device_ids = [int(item) for item in visible.split(",") if item.strip().isdigit()]
    return device_ids if device_ids else [0]


class Profiler:
    """
    The `Profiler` class collects the profiling data of Ascend inference.

    Everything executed between :func:`start` and :func:`stop`, or inside a ``with`` block, is collected, no
    matter how many models or rounds it covers. A ``with`` block calls :func:`start` on entry and :func:`stop`
    on exit. The raw data is written to the `output` directory in the CANN profiling format, so ``msprof``
    and MindStudio Insight can parse it directly.

    The object is independent of :class:`mindspore_lite.Context` and of the inference backend: the ACL offline
    path and the GE online path share the same process-wide CANN profiling session. It does not need
    ``[ascend_context] profiling_config_file``, and must not be mixed with it, because both end up in that same
    session.

    Only one live `Profiler` can collect in a process: a second :func:`start` raises instead of opening a
    second overlapping session.

    The object only supports Ascend. When CANN is missing or not configured, the constructor raises, while
    ``import mindspore_lite`` and the other backends keep working.

    Args:
        output (str): Directory of the raw profiling data. It is created when missing.
        aic_metrics (str, optional): AICore metric type, aligned with the CANN ``aclprofAicoreMetrics``.
            Optional: ``"ArithmeticUtilization"``, ``"PipeUtilization"``, ``"Memory"``, ``"MemoryL0"``,
            ``"ResourceConflictRatio"``, ``"MemoryUB"``, ``"None"``. Default: ``"PipeUtilization"``.
        profiler_level (int, optional): Shorthand of the collection switches. ``0`` collects ACL API and task
            time (mask ``0x003``), ``1`` adds AICore metrics (``0x007``), ``2`` adds runtime API (``0x107``),
            ``3`` further adds L2 cache, AICPU and msprofTx (``0x19F``). ``hccl`` and ``l2`` are applied on top
            of that mask: ``True`` sets the bit, while ``False`` does not clear a bit that ``profiler_level``
            already set, so ``profiler_level=3`` keeps collecting L2 even with ``l2=False``. Call
            :func:`set_mask` to clear such a bit or to control the switches exactly. Default: ``1``.
        hccl (bool, optional): Whether to collect the HCCL communication trace. ``True`` sets the bit on the
            current mask and ``False`` leaves the mask untouched; the HCCL bit is not part of any
            ``profiler_level``, so ``hccl=True`` always takes effect. Default: ``False``.
        l2 (bool, optional): Whether to collect L2 cache data. ``True`` sets the bit and ``False`` does not
            clear it; ``profiler_level=3`` already contains the L2 bit, so the value changes nothing there.
            Default: ``False``.

    Raises:
        TypeError: `output` is not a str, `aic_metrics` is not a str, `profiler_level` is not an int, or
            `hccl`/`l2` is not a bool.
        ValueError: `aic_metrics` or `profiler_level` is out of range, or `output` cannot be used as a directory.
        RuntimeError: The CANN profiler library cannot be loaded, which means the Ascend environment is missing.

    Examples:
        >>> import mindspore_lite as mslite
        >>> profiler = mslite.Profiler(output="./prof_data", aic_metrics="PipeUtilization", hccl=False)
        >>> profiler.start()
        >>> encoder.predict(encoder_inputs)
        >>> decoder.predict(decoder_inputs)
        >>> profiler.stop()
        >>> # or, with the same meaning. Device IDs must be set before the window opens, because
        >>> # the default is device 0 when ASCEND_RT_VISIBLE_DEVICES is unset:
        >>> profiler = mslite.Profiler(output="./prof_data")
        >>> profiler.set_device_ids([0])
        >>> with profiler:
        ...     encoder.predict(encoder_inputs)
        ...     decoder.predict(decoder_inputs)
    """

    def __init__(self, output, aic_metrics="PipeUtilization", profiler_level=1, hccl=False, l2=False):
        check_isinstance("output", output, str)
        check_isinstance("aic_metrics", aic_metrics, str)
        check_isinstance("profiler_level", profiler_level, int)
        check_isinstance("hccl", hccl, bool)
        check_isinstance("l2", l2, bool)
        if aic_metrics not in _AIC_METRICS:
            raise ValueError("For Profiler, aic_metrics should be one of {}, but got {}.".format(
                sorted(_AIC_METRICS), aic_metrics))
        if profiler_level not in _LEVEL_MASKS:
            raise ValueError("For Profiler, profiler_level should be one of {}, but got {}.".format(
                sorted(_LEVEL_MASKS), profiler_level))
        self._output = _prepare_output(output)
        self._aic_metrics = aic_metrics
        self._mask = _LEVEL_MASKS[profiler_level]
        if hccl:
            self._mask |= _MASK_HCCL_TRACE
        if l2:
            self._mask |= _MASK_L2CACHE
        self._device_ids = None
        self._lib = _load_profiler_lib()
        self._lock = threading.RLock()
        self._depth = 0
        self._initialized = False
        self._config = None
        self._exit_flush_registered = False
        self._device_data_warned = False

    @property
    def output(self):
        """
        Return the directory of the raw profiling data.

        Returns:
            str, the absolute path of the directory.
        """
        return self._output

    @property
    def mask(self):
        """
        Return the collection switch mask currently in effect.

        It starts as the mask of ``profiler_level`` with ``hccl`` and ``l2`` applied, and every
        :func:`set_mask` call overrides it bit by bit. Read it before :func:`start` to confirm which switches
        will be collected.

        Returns:
            int, the collection switch mask currently in effect.
        """
        return self._mask

    @property
    def device_ids(self):
        """
        Return the Ascend device IDs to be collected.

        When :func:`set_device_ids` has not been called, it returns the IDs in ``ASCEND_RT_VISIBLE_DEVICES``,
        or ``[0]`` when that variable is unset.

        Returns:
            list[int], the device IDs to be collected.
        """
        if self._device_ids:
            return list(self._device_ids)
        return _default_device_ids()

    def set_device_ids(self, device_ids):
        """
        Set the Ascend device IDs to be collected.

        Call it before :func:`start`. A capture window fixes its device list when it is created, so all devices
        must be given at once. Calling it while a window is open does not raise, but only the next
        :func:`start`, which opens a new window, uses the new list; the open window keeps its original list.

        Args:
            device_ids (Union[int, list[int], tuple[int]]): Logical device IDs of the current process, for
                example ``[0, 1]``. A single int means a one-element list, and a repeated id is collected once.
                Default: every id in ``ASCEND_RT_VISIBLE_DEVICES``, or ``[0]`` when it is unset.

        Raises:
            TypeError: `device_ids` is neither an int nor a list/tuple of int, or one of its elements is not an
                int. A bool is rejected as well, although it is a subclass of int.
            ValueError: `device_ids` is empty or contains a negative id.

        Examples:
            >>> profiler.set_device_ids([0, 1])
            >>> profiler.set_device_ids(0)  # the same as [0]
        """
        if isinstance(device_ids, int) and not isinstance(device_ids, bool):
            # A single device id is a shorthand of a one-element list.
            device_ids = [device_ids]
        elif not isinstance(device_ids, (list, tuple)):
            raise TypeError("For Profiler, device_ids should be an int or a list/tuple of int, but got {}."
                            .format(type(device_ids)))
        for index, device_id in enumerate(device_ids):
            # bool is a subclass of int, but it is not a device id.
            if isinstance(device_id, bool) or not isinstance(device_id, int):
                raise TypeError("For Profiler, device_ids element must be int, but got {} at index {}."
                                .format(type(device_id), index))
        # The same device must not be passed twice to one aclprofConfig, and the caller order is kept.
        unique_ids = list(dict.fromkeys(device_ids))
        if not unique_ids:
            raise ValueError("For Profiler, device_ids cannot be empty.")
        if any(device_id < 0 for device_id in unique_ids):
            raise ValueError("For Profiler, device_ids should be non-negative, but got {}.".format(unique_ids))
        self._device_ids = unique_ids

    def set_mask(self, **options):
        """
        Enable or disable individual collection switches.

        Supported names: ``acl_api`` (collecting ACL API calls), ``task_time`` (collecting task execution
        time), ``aicore_metrics`` (collecting AI Core metrics, which are determined by the construction
        parameter `aic_metrics`), ``aicpu`` (collecting AI CPU operator data), ``l2`` (collecting L2 cache
        data), ``hccl`` (collecting HCCL communication data), ``training_trace`` (collecting training
        iteration trace data), ``msproftx`` (collecting msprofTx data, which requires manual dotting in the
        service code), ``runtime_api`` (collecting Runtime API calls), and ``task_time_l0`` (collecting
        L0-level task time; if this function is enabled, the operator-level field is ``N/A``). They map one to
        one to the ``ACL_PROF_*`` bits of the CANN ``aclprofCreateConfig``, and they control the same mask
        that ``profiler_level``, ``hccl`` and ``l2`` set at construction time.

        The switches are applied bit by bit on the current mask: ``True`` sets the bit and ``False`` clears it,
        while the switches that are not passed keep the value they already have, so the call can be repeated.
        A capture window fixes the mask when it is opened, so calling this method while a window is open does
        not raise, but only the next window uses the new mask. The call is atomic: when one switch is rejected,
        none of them is applied.

        Args:
            options (dict): Switch name to bool.

        Raises:
            TypeError: A switch value is not a bool.
            ValueError: A switch name is unknown.

        Examples:
            >>> profiler.set_mask(aicpu=False, runtime_api=True, task_time_l0=True)
        """
        for name, enabled in options.items():
            if name not in _MASK_OPTIONS:
                raise ValueError("For Profiler, switch {} is not supported, please use one of {}.".format(
                    name, sorted(_MASK_OPTIONS)))
            check_isinstance(name, enabled, bool)
        # Apply only after every switch is accepted, so a typo cannot leave the mask half updated.
        for name, enabled in options.items():
            if enabled:
                self._mask |= _MASK_OPTIONS[name]
            else:
                self._mask &= ~_MASK_OPTIONS[name]

    def start(self):
        """
        Open a capture window.

        It can be called several times: a nested call is only counted, and a call after :func:`stop` starts a
        new round of collection.

        Raises:
            RuntimeError: Another profiling session already exists in this process, for example another live
                `Profiler`, a Context that enables ``[ascend_context] profiling_config_file``, or an outer
                ``msprof`` run.
            RuntimeError: The CANN profiling API fails.

        Examples:
            >>> profiler.start()
            >>> model.predict(inputs)
            >>> profiler.stop()
        """
        with self._lock:
            if self._depth > 0:
                self._depth += 1
                logging.warning("Profiler.start() is called again before stop(), reuse the current window.")
                return
            _reserve_session(self)
            try:
                self._init_session()
                self._open_window()
            except BaseException:
                self._discard_session()
                raise
            self._depth = 1

    def stop(self):
        """
        Close the capture window and flush the data to ``output``.

        It is safe to call it when no window is open. The raw data is complete when it returns, so ``msprof``
        can export it immediately. When the finalize step fails, the process-wide session marker is released
        anyway, so a later :func:`start` is not rejected.

        Raises:
            RuntimeError: The CANN profiling API fails.

        Examples:
            >>> profiler.stop()
        """
        with self._lock:
            if self._depth == 0:
                logging.warning("Profiler.stop() is called without a capture window, ignore it.")
                return
            self._depth -= 1
            if self._depth > 0:
                return
            try:
                self._close_window()
            finally:
                # A failed finalize must not keep the process-wide session marker: the nested
                # finally releases it in every case, so a later start() is not rejected.
                try:
                    self._close_session()
                finally:
                    self._drop_session()

    def close(self):
        """
        Close the capture window if it is open.

        It behaves like :func:`stop`, except that all nested windows are closed at once. The object can be
        restarted afterwards, but a new :class:`Profiler` is recommended for a new round of collection.

        Raises:
            RuntimeError: The CANN profiling API fails. The process-wide session marker is released anyway, so a
                later :func:`start` is not rejected.

        Examples:
            >>> profiler.close()
        """
        with self._lock:
            if self._depth == 0:
                # Nothing is open. Dropping the marker again is harmless and gives a way out
                # when an earlier close failed after releasing the window.
                self._drop_session()
                return
            self._depth = 1
            try:
                self._close_window()
            finally:
                self._depth = 0
                try:
                    self._close_session()
                finally:
                    self._drop_session()

    def __enter__(self):
        """Open the capture window and return this object."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the capture window."""
        self.stop()
        return False

    def _init_session(self):
        """Call aclprofInit once per capture cycle."""
        if self._initialized:
            return
        encoded = self._output.encode("utf-8")
        ret = self._lib.aclprofInit(encoded, len(encoded))
        if ret != _ACL_SUCCESS:
            raise RuntimeError("For Profiler, aclprofInit failed with ret {}, output {}. A profiling session may "
                               "already exist in this process, for example [ascend_context] "
                               "profiling_config_file set in a Context, or an outer msprof run; remove it or "
                               "reuse that session.".format(ret, self._output))
        self._initialized = True
        self._register_exit_flush()
        logging.info("Profiler initializes the CANN profiling session on %s.", self._output)

    def _open_window(self):
        """Create an aclprofConfig and start collecting on it."""
        device_ids = self.device_ids
        device_array = (ctypes.c_uint32 * len(device_ids))(*device_ids)
        config = self._lib.aclprofCreateConfig(device_array, len(device_ids), _AIC_METRICS[self._aic_metrics], None,
                                               self._mask)
        if not config:
            raise RuntimeError("For Profiler, aclprofCreateConfig failed for device {} with mask {}. The mask may "
                               "contain a switch that the installed CANN does not support.".format(
                                   device_ids, hex(self._mask)))
        self._config = config
        ret = self._lib.aclprofStart(config)
        if ret != _ACL_SUCCESS:
            self._close_window()
            raise RuntimeError("For Profiler, aclprofStart failed with ret {}.".format(ret))
        logging.info("Profiler starts collecting on device %s with mask %s.", device_ids, hex(self._mask))

    def _close_window(self):
        """Stop collecting and destroy the config handle."""
        config = self._config
        if config is None:
            return
        self._config = None
        ret = self._lib.aclprofStop(config)
        destroy_ret = self._lib.aclprofDestroyConfig(config)
        if ret != _ACL_SUCCESS:
            raise RuntimeError("For Profiler, aclprofStop failed with ret {}.".format(ret))
        if destroy_ret != _ACL_SUCCESS:
            raise RuntimeError("For Profiler, aclprofDestroyConfig failed with ret {}.".format(destroy_ret))

    def _close_session(self):
        """Finalize the CANN profiling session so that the data on disk is complete."""
        if not self._initialized:
            return
        self._initialized = False
        ret = self._lib.aclprofFinalize()
        if ret != _ACL_SUCCESS:
            raise RuntimeError("For Profiler, aclprofFinalize failed with ret {}.".format(ret))
        logging.info("Profiler flushes the profiling data to %s.", self._output)
        self._warn_if_no_device_data()

    def _warn_if_no_device_data(self):
        """Warn when only host data was written, which usually means a wrong device id."""
        if self._device_data_warned:
            return
        if glob.glob(os.path.join(self._output, "*", "device_*")) or glob.glob(
                os.path.join(self._output, "device_*")):
            return
        self._device_data_warned = True
        logging.warning("Profiler: no device-side data was written to %s. Check that set_device_ids() matches "
                        "the devices the models run on (default is [0] when ASCEND_RT_VISIBLE_DEVICES is unset).",
                        self._output)

    def _register_exit_flush(self):
        """Hold a reference to this object only while a capture window is open."""
        if not self._exit_flush_registered:
            atexit.register(self._flush_at_exit)
            self._exit_flush_registered = True

    def _unregister_exit_flush(self):
        """Drop the exit hook so that a closed Profiler can be garbage collected."""
        if self._exit_flush_registered:
            atexit.unregister(self._flush_at_exit)
            self._exit_flush_registered = False

    def _drop_session(self):
        """Release what a closed window holds at the process level."""
        self._unregister_exit_flush()
        _release_session(self)

    def _flush_at_exit(self):
        """Flush the capture window that is still open when the process exits."""
        with self._lock:
            # The interpreter is shutting down, so the hook is gone already.
            self._exit_flush_registered = False
            self._discard_session()

    def _discard_session(self):
        """Best-effort teardown of a capture window, used when a step above it failed."""
        try:
            self._close_window()
            self._close_session()
        # pylint: disable=broad-except
        except Exception as exc:
            logging.warning("Profiler: teardown of the capture window failed: %s.", exc)
        finally:
            self._depth = 0
            self._drop_session()
