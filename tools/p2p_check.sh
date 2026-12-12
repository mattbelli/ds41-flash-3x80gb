#!/usr/bin/env bash
# Check what TP3 needs from the PCIe fabric: link width/speed per card and GPU peer-to-peer read/write support.
set -euo pipefail
echo "== PCIe links (TP3 wants x16 on every card; a Gen3/Gen4 x4 link is the all-reduce bottleneck)"
nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,pcie.link.width.max --format=csv
echo "== P2P read support (OK on every pair = NCCL and sm80 ring3/CeRing all-reduce can use P2P)"
nvidia-smi topo -p2p r
echo "== P2P write support"
nvidia-smi topo -p2p w
