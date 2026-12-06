# RSInfer 调度策略热更新实验

这个实验在沐曦 C500 上用 vLLM V1 实现 RSInfer 的调度策略热更新。vLLM 负责模型加载、执行、KV/GDN 缓存和 OpenAI 兼容接口，实验通过 `--scheduler-cls` 接入可更新的排队策略。[RSInfer 上游项目](https://github.com/open-agent-infra/RSInfer)

每个策略提供 `priority(prompt_tokens: int) -> int`，数值越小越先调度。同优先级按到达时间排序。请求显式传入的非零优先级继续交给 vLLM。

`apply` 检查策略对引擎支持的所有输入长度都返回整数，再写入候选版本。`--dry-run` 只做检查。待已有请求跑完，下一次接收请求时，EngineCore 会加载候选和更新实际版本。`rollback` 提交上一个策略版本。`status` 同时显示 `desired_revision`、当前生效的 `revision` 和 EngineCore PID。策略源文件由实验操作者在本地提交。

## Qwen3.8-27B 实测

单张 MetaX C500 64 GiB 在隔离的 MACA 3.8.2.6 和 vLLM 0.28.0 环境中完成了 BF16 文本推理。checkpoint 位于 `/mnt/moark-models/Qwen3.8-27B`，18 个分片共约 51.75 GiB。引擎加载模型占用 50.22 GiB，日志报告 7.45 GiB 可用于缓存。启动配置为单卡、2K 上下文、单运行槽、eager 模式，前缀缓存关闭。[27B 实测结果](qwen38-result.json)

先到的 97-token 请求和后到的 17-token 请求同时排队。先到先服务、切换到短输入优先、回滚后，首 token 的顺序依次是长—短、短—长、长—短。两个请求各自的 12 个贪心输出 token ID 在三轮中相同，EngineCore PID 始终是 1977295。预演不提交变更，返回非整数优先级的候选被拒绝，已在途的请求继续使用原版本。[27B 实测结果](qwen38-result.json)

原环境的 Transformers 4.56.2 在配置阶段拒绝 `qwen3_5`，其 vLLM 0.10 模型注册表也没有 `Qwen3_5ForConditionalGeneration`。实测使用隔离的 vLLM 0.28.0、`vllm-metax` 0.28.0 和 `mcoplib` 0.4.13，宿主驱动为 3.8.30。官方配套环境见 [vLLM MetaX Quickstart](https://vllm-metax.readthedocs.io/en/v0.28.0/getting_started/quickstart.html#releases)。

### 复跑 27B

进入 `/data/rsinfer-vllm-c500`。如果仍在本次实验的容器内，可以直接使用已经准备的隔离环境。使用官方配套镜像时，在镜像中激活对应环境即可。

```bash
runtime=/tmp/rsinfer-maca-compat.LZfTmI25
export MACA_PATH="$runtime/opt/maca-3.8.2"
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
export CUCC_PATH="$MACA_PATH/tools/cu-bridge"
export CUDA_HOME="$CUCC_PATH"
export PATH="$runtime/venv/bin:$MACA_CLANG_PATH:$CUCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:/opt/mxdriver/lib"
```

使用有足够空闲显存的 C500 启动服务，首次编译 Triton 算子会增加启动时间。

```bash
export RSINFER_VLLM_RUN_DIR=$(mktemp -d /tmp/rsinfer-vllm.XXXXXXXX)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
printf '%s\n' "$RSINFER_VLLM_RUN_DIR"

vllm serve /mnt/moark-models/Qwen3.8-27B \
  --served-model-name qwen3.8-27b-rsi --host 127.0.0.1 --port 29383 \
  --language-model-only --dtype bfloat16 --mamba-ssm-cache-dtype float32 \
  --enforce-eager --gpu-memory-utilization 0.92 --no-async-scheduling --no-enable-prefix-caching \
  --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 1024 \
  --scheduling-policy priority --scheduler-cls rsinfer_vllm.scheduler.ReloadableScheduler

# 从另一终端执行，使用相同的 RSINFER_VLLM_RUN_DIR
python smoke.py --url http://127.0.0.1:29383 --model qwen3.8-27b-rsi
```

## vLLM 0.33.0 适配

上游 0.33.0 的 `--scheduler-cls` 可以加载现有的 `ReloadableScheduler`。实测用 Python 3.12、V1 Model Runner 和 `--no-async-scheduling`。Qwen3.8-27B 的本地配置和 tokenizer 可以加载，模型架构识别为 `Qwen3_5ForConditionalGeneration`。[上游调度器配置](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/scheduler.py#L231)

在实际 0.33.0 调度器中，97-token 和 17-token 请求先后通过了先到先服务、短输入优先和回滚的排队验证。测试通过调度器接口结束请求。同版 CPU 服务使用 Qwen3-0.6B 权重完成了单 token HTTP 输出。流式回归收到占用运行槽的请求的 token，并观察到了两个等待请求，随后在等待排队请求输出时超时。前缀缓存和输出一致性仍待在 27B GPU 服务上验证。[0.33.0 实测记录](vllm033-result.json)

沐曦 `v0.33.0-dev` 分支依赖 `torch==2.13.0+metax3.10.1.3`、同系列的沐曦 Triton 和 `mcoplib==0.4.16`。当前可访问的沐曦公开轮子索引无法解析上述 Torch 和 mcoplib 版本。独立解包的 MACA 3.10.1.11 运行库已在宿主驱动 3.8.30 上成功枚举 C500 并分配显存。27B 的 0.33 GPU 推理需要该开发分支配套镜像或 wheel。[沐曦开发分支依赖](https://github.com/MetaX-MACA/vLLM-metax/blob/e99d9b5721ef9439a7ea76172a09ea8e6b9f8bd8/requirements/maca_private.txt)

沐曦软件中心列有 C500 的 Python 3.12 离线包 `maca-pytorch2.13-py312-3.10.1.3-x86_64.tar.xz`，包内 Triton 和算子版本待核对。C500 公开镜像目录已列出 0.30.0，0.33.0 的开发镜像仍待取得。[PyTorch 离线包](https://developer.metax-tech.com/softnova/search?package_name=maca-pytorch2.13-py312-3.10.1.3-x86_64.tar.xz&chip_name=MXC500) · [C500 镜像目录](https://developer.metax-tech.com/softnova/docker?chip_name=MXC500&package_kind=AI&ai_frame=vllm-metax)

## 在原环境复跑小模型

在原环境的 vLLM 0.10 上，Qwen3-0.6B BF16 通过了相同的调度与贪心输出检查，热切换和回滚后各复用 160 个已缓存的前缀 token。另用 Qwen3-4B BF16 验证了相同的排队顺序切换和缓存保留。[小模型实测结果](smoke-result.json)

在 `/data/rsinfer-vllm-c500` 执行以下命令，使用当前的沐曦版 vLLM 0.10 环境。

```bash
export RSINFER_VLLM_RUN_DIR=$(mktemp -d /tmp/rsinfer-vllm.XXXXXXXX)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V1=1
printf '%s\n' "$RSINFER_VLLM_RUN_DIR"

vllm serve /mnt/moark-models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b-rsi --host 127.0.0.1 --port 29382 \
  --dtype bfloat16 --enforce-eager --gpu-memory-utilization 0.08 \
  --max-model-len 1024 --max-num-seqs 1 --max-num-batched-tokens 256 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --scheduling-policy priority --scheduler-cls rsinfer_vllm.scheduler.ReloadableScheduler
```

在另一终端进入同一目录，把 `RSINFER_VLLM_RUN_DIR` 设为同一个路径。实验脚本会发起一个占住运行槽的请求和两个排队请求，检查实际首 token 顺序、输出 token、进程 PID 和前缀缓存命中。

```bash
python smoke.py --url http://127.0.0.1:29382 --model qwen3-0.6b-rsi --check-prefix-cache
```

也可以逐条执行，下一个请求会触发已提交策略的加载。

```bash
python -m rsinfer_vllm.policy status
python -m rsinfer_vllm.policy apply --source short_prompt.py --dry-run
python -m rsinfer_vllm.policy apply --source short_prompt.py
python -m rsinfer_vllm.policy rollback
```
