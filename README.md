# RSInfer 调度策略热更新 · vLLM 0.33.0

这个仓库通过 vLLM V1 的 `--scheduler-cls` 接入 RSInfer 调度策略。策略实现 `priority(prompt_tokens: int) -> int`，数值越小越先处理，同优先级按到达时间排序。调用方显式提交的非零优先级仍由 vLLM 处理。[RSInfer 上游](https://github.com/open-agent-infra/RSInfer)

`apply` 校验策略并提交候选版本，`--dry-run` 只做校验。引擎在运行中和排队中的请求都结束后，由下一次请求触发切换。`rollback` 提交上一个策略，按相同条件生效。`status` 显示期望版本、已生效版本和 EngineCore PID。策略是由操作者本地提交的 Python 源码。

## 0.33.0 实测

- 单张 MetaX C500 64 GiB，Qwen3-8B BF16、MACA FlashAttention、2K 上下文、单运行槽、eager 和前缀缓存。两轮测试共用一次模型加载，EngineCore PID 始终为 102635。两轮均观察到 FCFS、短输入优先、回滚的首 token 顺序依次为长—短、短—长、长—短。贪心输出一致，缓存命中依次为 0、160、160 token。 [C500 实测](vllm033-c500-result.json)
- 上游 vLLM 0.33.0 CPU wheel 使用 Qwen3-0.6B FP32 通过同一套 HTTP 流式回归，缓存命中依次为 0、128、128 token。 [CPU 实测](vllm033-cpu-result.json)

单卡实测使用 vLLM `0.33.0+empty` 和从 MetaX 开发分支提交 `9a3e3fc4b3200c3ef5d5090de32f0346e78dcfcd` 构建的插件，复用本机 MACA 3.8.4.9、MetaX Torch 2.10.0、Triton 3.6.0 和 mcoplib 0.4.13。该开发分支声明的配套版本为 MetaX Torch 2.13.0、对应的 Triton 和 mcoplib 0.4.16。Sage2.1flash 八卡尚待在目标环境验证。 [MetaX 开发分支依赖](https://github.com/MetaX-MACA/vLLM-metax/blob/9a3e3fc4b3200c3ef5d5090de32f0346e78dcfcd/requirements/maca_private.txt)

## 单卡复跑

先激活已配置 MACA 运行库的 vLLM 0.33.0 MetaX 环境。在此次实测的机器上，可以运行 `source /data/rsinfer-single-card/current-env/bin/activate`。以下命令从仓库目录执行。按需替换模型权重路径。

```bash
export RSINFER_VLLM_RUN_DIR="$(mktemp -d /tmp/rsinfer-vllm.XXXXXXXX)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
printf '%s\n' "$RSINFER_VLLM_RUN_DIR"

vllm serve /mnt/moark-models/Qwen3-8B \
  --host 127.0.0.1 --port 29384 --served-model-name qwen3-8b-rsinfer033 \
  --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager \
  --gpu-memory-utilization 0.37 --max-model-len 2048 \
  --max-num-seqs 1 --max-num-batched-tokens 1024 --no-async-scheduling \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --scheduling-policy priority --scheduler-cls rsinfer_vllm.scheduler.ReloadableScheduler
```

第二个终端激活相同环境，进入仓库目录，将 `RSINFER_VLLM_RUN_DIR` 设为第一个终端打印的路径，再执行：

```bash
python smoke.py --url http://127.0.0.1:29384 --model qwen3-8b-rsinfer033 --check-prefix-cache
```

也可以逐条提交和查看策略。

```bash
python -m rsinfer_vllm.policy status
python -m rsinfer_vllm.policy apply --source short_prompt.py --dry-run
python -m rsinfer_vllm.policy apply --source short_prompt.py
python -m rsinfer_vllm.policy rollback
```
