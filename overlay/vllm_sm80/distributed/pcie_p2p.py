# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The opt-in PCIe peer-to-peer leg of the custom all-reduce topology check.

Upstream's ``is_fully_connected`` answers yes only for NVLink, and
``CustomAllreduce`` refuses more than two GPUs that are not fully connected.
With ``VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1`` the fork's CUDA platform
(``vllm_sm80.platform``) also counts a group whose every pair reports working
PCIe peer-to-peer. The bytes-moving ``gpu_p2p_access_check`` probe stays
mandatory behind it: ``VLLM_SKIP_P2P_CHECK`` is not honoured under the flag.

NVML handles, the device count and the visible-to-physical map are read from
``vllm.platforms.cuda`` at call time, so this module imports no CUDA code.
"""

import os
from collections.abc import Sequence

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def pcie_p2p_custom_allreduce_allowed() -> bool:
    """Whether the opt-in PCIe peer-to-peer custom all-reduce may be used.

    VLLM_CUSTOM_ALLREDUCE_PCIE_P2P asks for it. This also refuses when
    PyTorch's expandable_segments allocator is on, because the two cannot work
    together: CustomAllreduce takes legacy CUDA IPC handles on its captured
    CUDA-graph buffers (``cudaIpcGetMemHandle`` in ``get_graph_buffer_ipc_meta``),
    and that call returns ``cudaErrorInvalidValue`` for VMM-backed expandable
    allocations. Left unguarded the combination kills every worker part-way
    through startup, reporting only ``Cuda error ... 'invalid argument'`` from
    custom_all_reduce.cuh with nothing to connect it to the allocator.

    Refusing here instead leaves the host-staged path serving (with
    VLLM_SM80_ALLREDUCE=1; NCCL otherwise), so the flag is safe to leave
    set: it simply does nothing until the allocator allows it.
    """
    if not envs.VLLM_CUSTOM_ALLREDUCE_PCIE_P2P:
        return False
    if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        logger.warning_once(
            "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1 is ignored because "
            "PYTORCH_CUDA_ALLOC_CONF contains expandable_segments:True. The "
            "custom all-reduce needs legacy CUDA IPC handles for its captured "
            "graph buffers and the VMM allocator cannot provide them. Unset "
            "expandable_segments to use the device-memory path; until then the "
            "host-staged all-reduce keeps serving."
        )
        return False
    return True


def pcie_p2p_same_numa_required() -> bool:
    """Whether PCIe P2P must be restricted to GPUs on the same NUMA node.

    Default True (``VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA=1``). Protects
    dual-socket EPYC/Xeon hosts from cross-socket BAR1 P2P kernel panics
    (e.g. ForceP2P=0x11 advertising cross-socket peer access that hangs or
    panics the host root complex).
    """
    raw = os.environ.get("VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(getattr(envs, "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA", True))


def normalize_pci_bus_id(pci_bus_id: str | bytes) -> str:
    """Normalize NVML/sysfs PCI bus ID (e.g. '00000000:81:00.0' -> '0000:81:00.0')."""
    if isinstance(pci_bus_id, bytes):
        pci_bus_id = pci_bus_id.decode("utf-8", errors="ignore")
    bdf = pci_bus_id.strip().rstrip("\x00").lower()
    parts = bdf.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        bdf = f"{parts[0][4:]}:{parts[1]}:{parts[2]}"
    return bdf


def read_pci_numa_node(
    pci_bus_id: str | bytes, sysfs_root: str = "/sys/bus/pci/devices"
) -> int | None:
    """Read Linux PCI sysfs ``numa_node`` for a PCI BDF, or None if unavailable."""
    bdf = normalize_pci_bus_id(pci_bus_id)
    if not bdf:
        return None
    numa_path = os.path.join(sysfs_root, bdf, "numa_node")
    try:
        with open(numa_path, encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def get_physical_device_numa_node(
    physical_device_id: int,
    *,
    use_nvml: bool = True,
    sysfs_root: str = "/sys/bus/pci/devices",
) -> int | None:
    """Resolve a physical CUDA device's PCI NUMA node via NVML or torch props."""
    from vllm.platforms import cuda as cuda_platform

    if use_nvml:
        try:
            pynvml = cuda_platform.pynvml
            handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)
            pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
            bus_id = getattr(pci_info, "busId", None) or getattr(
                pci_info, "busIdLegacy", None
            )
            if bus_id:
                node = read_pci_numa_node(bus_id, sysfs_root=sysfs_root)
                if node is not None:
                    return node
        except Exception as exc:
            logger.debug(
                "PCIe P2P NUMA query via NVML failed for physical GPU %d (%s).",
                physical_device_id,
                exc,
            )

    try:
        count = cuda_platform._cuda_device_count_stateless()
        for visible in range(count):
            phys = cuda_platform.CudaPlatformBase.visible_device_id_to_physical_device_id(
                visible
            )
            if phys == physical_device_id:
                return get_visible_device_numa_node(visible, sysfs_root=sysfs_root)
    except Exception as exc:
        logger.debug(
            "PCIe P2P NUMA fallback failed for physical GPU %d (%s).",
            physical_device_id,
            exc,
        )
    return None


def get_visible_device_numa_node(
    visible_device_id: int,
    *,
    sysfs_root: str = "/sys/bus/pci/devices",
) -> int | None:
    """Resolve a visible CUDA device's PCI NUMA node without touching P2P."""
    from vllm.platforms import cuda as cuda_platform

    # Prefer NVML (avoids CUDA context initialization in launcher processes).
    try:
        phys = cuda_platform.CudaPlatformBase.visible_device_id_to_physical_device_id(
            visible_device_id
        )
        pynvml = cuda_platform.pynvml
        handle = pynvml.nvmlDeviceGetHandleByIndex(phys)
        pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
        bus_id = getattr(pci_info, "busId", None) or getattr(
            pci_info, "busIdLegacy", None
        )
        if bus_id:
            node = read_pci_numa_node(bus_id, sysfs_root=sysfs_root)
            if node is not None:
                return node
    except Exception:
        pass

    try:
        props = torch.cuda.get_device_properties(visible_device_id)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        return read_pci_numa_node(bdf, sysfs_root=sysfs_root)
    except Exception as exc:
        logger.debug(
            "PCIe P2P NUMA query via torch props failed for visible GPU %d (%s).",
            visible_device_id,
            exc,
        )
        return None


def devices_share_numa(numa_nodes: Sequence[int | None]) -> bool:
    """True unless two or more devices report distinct non-negative NUMA nodes.

    Single-NUMA / VM hosts commonly expose ``numa_node == -1`` or omit sysfs;
    only distinct valid non-negative NUMA nodes (e.g. ``{0, 1}``) split a group.
    """
    distinct = {n for n in numa_nodes if n is not None and n >= 0}
    return len(distinct) <= 1


def nvml_caps_index(name: str) -> int | None:
    """The integer value of a pynvml P2P caps-index constant, or None.

    ``nvmlDeviceGetP2PStatus`` passes this straight to ctypes, so it has to be
    a real int. vLLM's vendored pynvml declares
    ``NVML_P2P_CAPS_INDEX_READ = (0,)`` -- a 1-tuple, from a stray trailing
    comma -- which ctypes refuses to convert. Unwrap that spelling rather than
    depend on the typo being fixed, and treat anything else as absent so the
    caller falls back to torch.
    """
    from vllm.platforms import cuda as cuda_platform

    value = getattr(cuda_platform.pynvml, name, None)
    if isinstance(value, tuple) and len(value) == 1:
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _nvml_pcie_p2p_fully_connected(physical_device_ids: list[int]) -> bool:
    """True when NVML reports READ *and* WRITE P2P OK for every ordered pair.

    Returns False -- not an error -- when this pynvml does not expose the READ
    and WRITE caps indices, so the caller can fall back to torch's peer query.
    """
    from vllm.platforms import cuda as cuda_platform

    pynvml = cuda_platform.pynvml
    read_index = nvml_caps_index("NVML_P2P_CAPS_INDEX_READ")
    write_index = nvml_caps_index("NVML_P2P_CAPS_INDEX_WRITE")
    if read_index is None or write_index is None:
        logger.debug(
            "pynvml exposes no usable NVML_P2P_CAPS_INDEX_READ/_WRITE; using"
            " torch.cuda.can_device_access_peer for the PCIe P2P check."
        )
        return False
    try:
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i == j:
                    continue
                for caps_index in (read_index, write_index):
                    status = pynvml.nvmlDeviceGetP2PStatus(
                        handle, peer_handle, caps_index
                    )
                    if status != pynvml.NVML_P2P_STATUS_OK:
                        return False
    except Exception as exc:
        # Deliberately broad. Besides NVMLError this has to survive a pynvml
        # whose constants or signatures do not match the loaded libnvidia-ml,
        # which surfaces as ctypes.ArgumentError rather than NVMLError. The
        # torch fallback below answers the same question; a driver quirk here
        # must never be the reason a server fails to start.
        logger.debug("NVML PCIe P2P query failed (%s).", exc)
        return False
    return True


def _torch_p2p_fully_connected(physical_device_ids: list[int]) -> bool:
    """True when torch reports peer access both ways for every pair.

    ``can_device_access_peer`` takes visible ordinals, so the physical IDs are
    translated back through the device-control env var first.
    """
    from vllm.platforms import cuda as cuda_platform

    try:
        physical_to_visible = {
            cuda_platform.CudaPlatformBase.visible_device_id_to_physical_device_id(
                visible
            ): visible
            for visible in range(cuda_platform._cuda_device_count_stateless())
        }
        ordinals = [physical_to_visible[pid] for pid in physical_device_ids]
    except Exception as exc:
        logger.debug("PCIe P2P check: cannot map physical device ids (%s).", exc)
        return False
    for i, a in enumerate(ordinals):
        for j, b in enumerate(ordinals):
            if i == j:
                continue
            try:
                if not torch.cuda.can_device_access_peer(a, b):
                    return False
            except Exception as exc:
                logger.debug("PCIe P2P check failed for %d->%d (%s).", a, b, exc)
                return False
    return True


def pcie_p2p_fully_connected(
    physical_device_ids: list[int], *, use_nvml: bool
) -> bool:
    """The opt-in PCIe leg of ``is_fully_connected``.

    Gated on VLLM_CUSTOM_ALLREDUCE_PCIE_P2P. A True here only says the
    driver *advertises* peer access; it never stands alone. CustomAllreduce
    still has to pass ``gpu_p2p_access_check``, the probe that actually moves
    bytes between the cards, and the same env makes that probe mandatory.
    """
    if not pcie_p2p_custom_allreduce_allowed():
        return False
    if len(physical_device_ids) < 2:
        return False
    device_list = ", ".join(str(i) for i in physical_device_ids)
    if pcie_p2p_same_numa_required():
        numa_nodes = [
            get_physical_device_numa_node(pid, use_nvml=use_nvml)
            for pid in physical_device_ids
        ]
        if not devices_share_numa(numa_nodes):
            logger.warning_once(
                "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA=1: devices [%s] span "
                "multiple PCIe NUMA nodes (%s), so this group is NOT treated as "
                "PCIe P2P fully connected (avoids cross-socket P2P panics).",
                device_list,
                ", ".join(str(n) for n in numa_nodes),
            )
            return False
    connected = use_nvml and _nvml_pcie_p2p_fully_connected(physical_device_ids)
    if not connected:
        connected = _torch_p2p_fully_connected(physical_device_ids)
    # `*_once` de-duplicates on the arguments, so they have to be hashable.
    if connected:
        logger.info_once(
            "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1 and every pair of devices"
            " [%s] reports working PCIe peer-to-peer, so this group counts as"
            " fully connected for the custom all-reduce. The"
            " gpu_p2p_access_check probe still has to pass before it is used.",
            device_list,
        )
    else:
        logger.warning_once(
            "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1, but PCIe peer-to-peer is not"
            " available for every pair of devices [%s]. The custom all-reduce"
            " stays disabled for more than two GPUs.",
            device_list,
        )
    return connected
