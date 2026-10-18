#!/usr/bin/env bash
# 论文五 · 服务器接力链:代价复测 -> 5 种子统计 -> 自动回传
# 用法: bash scripts/chain_server.sh   (本地 git-bash 运行;后台挂 notify)
set -u
H="${SSH_HOST:?set SSH_HOST}"
P="${SSH_PORT:?set SSH_PORT}"
LOCAL="${RD_ROOT}"
SSH="ssh -o ConnectTimeout=15 -o BatchMode=yes -p $P $H"

echo "[chain] $(date +%H:%M:%S) 等待代价复测结束 ..."
while $SSH 'pgrep -f "make_cost_bench.py" > /dev/null' 2>/dev/null; do sleep 60; done
echo "[chain] 代价复测结束,下载 cost_bench.csv"
scp -P $P -q "$H:${RD_ROOT}/out/cost_bench.csv" "$LOCAL/out/cost_bench.csv" \
  && echo "[chain] cost_bench.csv OK ($(wc -l < "$LOCAL/out/cost_bench.csv") 行)"
$SSH 'grep -c "\[ERR\]" ${RD_ROOT}/logs/cost_bench_gc10.log 2>/dev/null' || true

echo "[chain] 启动 5 种子统计(4 新种子 × 2 数据集 × 3 格 × 4 臂 = 96 格)"
$SSH 'cd ${RD_ROOT}/rd && export PATH="$HOME/miniconda3/bin:$PATH" && \
  setsid nohup python -u server_multiseed.py --seeds 7,13,99,2024 \
    --cells "clean:0,haze:2,lowlight_noise:2" \
    --arms identity,clahe,bilateral,edsr \
    > ${RD_ROOT}/logs/multiseed.log 2>&1 < /dev/null & \
  sleep 3; pgrep -af server_multiseed.py | grep -v bash | head -2'
sleep 45
echo "[chain] 启动确认:"
$SSH 'pgrep -af server_multiseed.py | grep -v bash | head -2; tail -3 ${RD_ROOT}/logs/multiseed.log'

echo "[chain] 等待 5 种子统计结束 ..."
while $SSH 'pgrep -f "server_multiseed.py" > /dev/null' 2>/dev/null; do sleep 120; done
echo "[chain] 5 种子结束,下载 results_multiseed.csv"
scp -P $P -q "$H:${RD_ROOT}/out/results_multiseed.csv" "$LOCAL/out/results_multiseed.csv" \
  && echo "[chain] results_multiseed.csv OK ($(($(wc -l < "$LOCAL/out/results_multiseed.csv")-1)) 行)"
$SSH 'echo "--- 末尾 ---"; tail -3 ${RD_ROOT}/logs/multiseed.log; echo "--- 错误数 ---"; grep -c "\[ERR\]" ${RD_ROOT}/logs/multiseed.log'
echo "[chain] $(date +%H:%M:%S) ALL_DONE —— 服务器可以关机了"
