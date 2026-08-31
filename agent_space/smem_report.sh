#!/bin/bash
# Traced SharedStorage size for the SM100 bwd main kernel, for the configs the
# 2-CTA sK/sV allocation change can move. Requires the SMEM print at
# flash_bwd_sm100.py:1026 to be enabled.
cd /tmp
P=/root/repos/flash-attention/agent_space
run() { echo "--- $1 ---"; shift; CUDA_VISIBLE_DEVICES=0 timeout 600 env "$@" 2>&1 | grep "^SMEM:"; }
run "hdim64 2CTA MHA" FA_BWD_2CTA_HDIM64=1 /root/.venv/bin/python3 $P/probe_2cta_hdim64.py
run "hdim64 1CTA MHA" FA_BWD_2CTA_HDIM64=0 /root/.venv/bin/python3 $P/probe_2cta_hdim64.py
run "hdim128 2CTA MHA" FA_BWD_2CTA_HDIM64=0 /root/.venv/bin/python3 $P/probe_dq_where_d128.py
run "hdim64 2CTA GQA" FA_BWD_2CTA_HDIM64=1 /root/.venv/bin/python3 $P/probe_2cta_hdim64_gqa.py
run "hdim64 1CTA GQA" FA_BWD_2CTA_HDIM64=0 /root/.venv/bin/python3 $P/probe_2cta_hdim64_gqa.py
