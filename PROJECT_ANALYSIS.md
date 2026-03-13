# SkyRL-qwen3.5 Harbor 训练流程深度分析

## 一、总体概述

本项目是 **SkyRL** 框架与 **Harbor** 代码评测框架的集成，用于对 Qwen3.5-9B 模型进行 **GRPO (Group Relative Policy Optimization)** 强化学习训练。核心目标是：让模型在 CodeContests 编程竞赛任务上，通过与沙箱环境交互（多轮对话 Agent），学会编写正确的代码解决方案。

### 整体数据流

```
run_codecontest.sh (启动脚本)
  └─> main_harbor.py (入口)
        ├─> HarborSkyRLConfig (配置解析)
        ├─> initialize_ray() (Ray 集群初始化)
        └─> HarborExp.run()
              ├─> HarborTaskDataset (加载任务数据)
              ├─> InferenceEngineClient (推理引擎)
              ├─> HarborGenerator (轨迹生成)
              │     └─> Harbor Trial (沙箱中运行 Agent)
              └─> RayPPOTrainer (GRPO 训练循环)
```

---

## 二、文件逐一分析

---

### 1. `run_codecontest.sh` — 启动脚本

**路径**: `examples/train_integrations/harbor/run_codecontest.sh`

**作用**: 整个训练流程的入口 shell 脚本，负责：

- 设置环境变量（CUDA 设备、Wandb API Key、Daytona API Key）
- 定义数据路径（CodeContests 训练集、OpenThoughts-TB-dev 验证集）
- 定义输出目录（trials、checkpoints、exports、logs）
- 配置训练超参数（batch size、学习率、GRPO 参数等）
- 指定 chat template 路径（`qwen3_acc_thinking.jinja2`）
- 配置推理引擎（8 GPU、vLLM 后端、NCCL 权重同步）
- 配置速率限制（5 trajectories/s、最大 32 并发）
- 通过 `uv run` 启动 `main_harbor` 模块

**关键参数**:
- 模型: `Qwen3.5-9B`
- 策略: `fsdp2` (Fully Sharded Data Parallel v2)
- 算法: `grpo` (Group Relative Policy Optimization)
- 每个 prompt 采样 8 条轨迹，评估时采样 4 条
- 最大序列长度: 32768 tokens
- 学习率: 1e-6

---

### 2. `main_harbor.py` — 主入口

**路径**: `examples/train_integrations/harbor/entrypoints/main_harbor.py`

**作用**: Python 层面的主入口，负责配置解析、Ray 初始化和训练启动。

**核心模块**:

- **`HarborGeneratorConfig`** (继承 `GeneratorConfig`): 在标准生成器配置基础上增加了 `rate_limit` 字段（`RateLimiterConfig`），用于控制 Harbor Trial 的提交速率。

- **`HarborSkyRLConfig`** (继承 `SkyRLTrainConfig`): 在标准训练配置基础上增加了 `harbor_trial_config` 字典，存储 Harbor 特有的 Trial 配置（Agent 类型、沙箱环境、验证器等）。

- **`HarborExp`** (继承 `BasePPOExp`): 核心实验类，重写了：
  - `get_generator()`: 返回 `HarborGenerator` 而非默认的 `SkyRLGymGenerator`
  - `get_train_dataset()`: 返回 `HarborTaskDataset` 而非默认的 `PromptDataset`
  - `get_eval_dataset()`: 同上

- **`_deep_merge()`**: 递归合并字典，用于将 CLI 覆盖参数合并到 YAML 默认配置上。

- **`main()`**: 流程为 → 解析 CLI 参数 → 加载 Harbor 默认 YAML → 合并配置 → 验证 → 初始化 Ray → 在 Ray remote 中启动训练。

---

### 3. `main_harbor_generate.py` — 调试用生成入口

**路径**: `examples/train_integrations/harbor/entrypoints/main_harbor_generate.py`

**作用**: 仅用于调试目的的独立生成脚本，不进行训练，只生成少量轨迹（默认 10 条）来验证 Harbor 集成是否正常工作。

**核心逻辑**:
- 继承 `BasePPOExp`，但重写 `run()` 方法，只执行生成步骤
- 从训练数据集取前 10 个样本，构建 `GeneratorInput`，调用 `generator.generate()` 生成轨迹

---

### 4. `harbor_generator.py` — Harbor 轨迹生成器（核心）

**路径**: `examples/train_integrations/harbor/harbor_generator.py`

**作用**: 这是整个 Harbor 集成的核心文件，负责将 SkyRL 的训练循环与 Harbor 的 Agent 评测框架连接起来。

**核心类**:

#### `HarborAgentOutput` (dataclass)
存储单条轨迹的输出：
- `response_ids`: 模型生成的 token ID 序列
- `reward`: 奖励值（来自 Harbor 验证器）
- `stop_reason`: 停止原因（complete / context_length / error / agent_timeout）
- `loss_mask`: 损失掩码（控制哪些 token 参与训练）
- `prompt_ids`: 提示 token ID
- `trajectory_id`: 轨迹标识
- `summarization_count`: 上下文摘要次数
- `num_turns`: Agent 交互轮数

#### `HarborGenerator` (继承 `GeneratorInterface`)

**初始化** (`__init__`):
- 从配置中构建 Harbor TrialConfig 模板
- 设置模型名称为 `hosted_vllm/{served_model_name}` 格式（LiteLLM 格式）
- 设置 API base URL 指向本地 vLLM HTTP 端点
- 读取自定义 chat template 文件内容
- 初始化速率限制器

**生成** (`generate`):
- 接收一批 prompts 和 trajectory_ids
- 使用 `asyncio.TaskGroup` 并发执行所有 `harbor_agent_loop`
- 收集所有输出后，调用 `_mask_failed_instances_and_compute_metrics` 处理失败实例
- 返回标准 `GeneratorOutput` 格式

**单条轨迹执行** (`harbor_agent_loop`):
- 每条轨迹最多重试 2 次（`MAX_NUM_RETRIES_PER_TRIAL`）
- 每次重试创建全新的 `Trial` 对象（确保 Agent 状态干净）
- 通过速率限制器控制并发：`async with self._rate_limiter`
- 调用 `trial.run()` 在沙箱中执行 Agent
- 处理各种异常情况：
  - `AgentTimeoutError`: 不重试，直接标记为 timeout
  - `ContextLengthExceededError`: 不重试，reward=0，继续训练
  - 无验证结果: 重试
  - 正常完成: 从 `verifier_result.rewards["reward"]` 获取奖励
- 成功后提取 `chat_history`，用 tokenizer 编码为 token IDs
- 使用 `get_response_ids_and_loss_mask_from_messages` 构建 response_ids 和 loss_mask
- 应用 overlong filtering（超长序列的 loss_mask 全部置零）
- 截断到最大允许长度

**失败实例处理** (`_mask_failed_instances_and_compute_metrics`):
- 统计 timeout 和 error 轨迹数量
- 对于同一 instance_id 下有任何失败的轨迹，整组都被 mask（response_ids=[0], loss_mask=[0]）
- 计算成功轨迹的 rollout metrics

---

### 5. `dataset.py` — Harbor 任务数据集

**路径**: `examples/train_integrations/harbor/dataset.py`

**作用**: 加载 Harbor 格式的任务数据。

**核心逻辑**:
- 接收一组文件/目录路径
- 遍历每个路径，查找包含 `instruction.md` 文件的有效任务目录
- 每个数据项返回 `{"prompt": 任务目录路径, "env_class": None, "env_extras": {...}, "uid": 索引}`
- 注意：这里的 `prompt` 不是文本，而是任务目录的路径，Harbor Trial 会从中读取任务描述

---

### 6. `prepare_harbor_dataset.py` — 数据集准备脚本

**路径**: `examples/train_integrations/harbor/prepare_harbor_dataset.py`

**作用**: 从 HuggingFace Hub 下载数据集并解压为 Harbor 任务格式。

**核心逻辑**:
- 使用 `huggingface_hub.snapshot_download` 下载数据集
- 查找包含 `path` 和 `task_binary` 列的 parquet 文件
- 使用多进程（8 workers）并行解压 tar 归档到目标目录
- 每个任务解压为一个包含 `instruction.md` 的目录
- 如果没有 parquet 文件，直接创建符号链接
- 包含路径安全检查（防止路径遍历攻击）

---

### 7. `harbor_trial_config/default.yaml` — Harbor Trial 默认配置

**路径**: `examples/train_integrations/harbor/harbor_trial_config/default.yaml`

**作用**: Harbor Trial 的默认配置模板，定义了 Agent、环境和验证器的参数。

**关键配置**:
- **Agent**: `terminus-2`，超时 1200 秒，最大 32 轮交互，temperature=1.0
- **模型信息**: max_input_tokens=32768, max_output_tokens=32768, 成本设为 0（本地训练）
- **LLM 调用参数**: timeout=900s, max_retries=0, top_p=1.0, top_k=-1, min_p=0.0
- **环境**: Daytona 沙箱，1 CPU / 1024MB 内存 / 1024MB 存储
- **验证器**: 启用（disable=false）

---

### 8. `main_base.py` — 基础训练实验类

**路径**: `skyrl/train/entrypoints/main_base.py`

**作用**: SkyRL 训练框架的基础实验类，提供完整的训练流程骨架。

**核心类 `BasePPOExp`**:

- **`__init__`**: 初始化 tokenizer、训练/评估数据集、Ray placement group
- **`get_colocate_pg`**: 创建 Ray placement group，将推理引擎和训练 worker 放在同一组 GPU 上
- **`get_generator`**: 默认返回 `SkyRLGymGenerator`（Harbor 集成中被重写）
- **`get_trainer`**: 创建 `RayPPOTrainer` 实例
- **`get_tracker`**: 创建实验追踪器（支持 wandb 等）
- **`get_inference_client`**: 创建推理引擎客户端（支持 legacy Ray actors 和新 HTTP 模式）
- **`_setup_trainer`**: 完整的训练器设置流程：
  1. 创建输出目录
  2. 根据策略（fsdp/fsdp2/megatron）导入对应的 Worker 类
  3. 初始化 tracker、inference engine client、generator、trainer
  4. 构建模型（PolicyWorker, CriticWorker, RefWorker）
- **`run`**: 调用 `_setup_trainer()` 然后 `trainer.train()`

**推理引擎创建**:
- `create_ray_wrapped_inference_engines_from_config`: 本地模式，创建 Ray wrapped vLLM 引擎
- `create_remote_inference_engines_from_config`: 远程模式，连接外部推理服务

---

### 9. `config.py` — 配置系统

**路径**: `skyrl/train/config/config.py`

**作用**: SkyRL 的完整类型化配置系统，使用 Python dataclass 定义所有配置项。

**配置层次结构**:

```
SkyRLTrainConfig (顶层)
├── DataConfig              # 训练/验证数据路径
├── TrainerConfig           # 训练器配置
│   ├── PlacementConfig     # GPU 放置策略
│   ├── PolicyConfig        # 策略模型配置
│   │   ├── ModelConfig     # 模型路径 + LoRA
│   │   ├── OptimizerConfig # 优化器参数
│   │   └── FSDPConfig      # FSDP 分片配置
│   ├── RefConfig           # 参考模型配置
│   ├── CriticConfig        # 评论家模型配置
│   ├── AlgorithmConfig     # 算法配置
│   │   ├── KLCtrlConfig    # KL 散度控制
│   │   ├── OffPolicyCorrectionConfig  # 离策略修正
│   │   ├── DynamicSamplingConfig      # 动态采样
│   │   └── ...
│   └── FullyAsyncConfig    # 全异步训练配置
├── GeneratorConfig         # 生成器配置
│   ├── InferenceEngineConfig  # 推理引擎配置
│   ├── SamplingParams         # 采样参数
│   └── ChatTemplateConfig     # Chat 模板配置
└── EnvironmentConfig       # 环境配置
```

**关键功能**:
- `from_cli_overrides()`: 从命令行参数构建配置，支持新格式和 legacy 格式
- `build_nested_dataclass()`: 递归构建嵌套 dataclass
- `make_config()`: 工厂函数，快速创建自定义配置子类

---

### 10. `generators/base.py` — 生成器接口

**路径**: `skyrl/train/generators/base.py`

**作用**: 定义生成器的抽象接口和数据类型。

**核心类型**:
- **`TrajectoryID`**: 轨迹标识（instance_id + repetition_id）
- **`BatchMetadata`**: 批次元数据（global_step + training_phase）
- **`GeneratorInput`**: 生成器输入（prompts, env_classes, sampling_params, trajectory_ids 等）
- **`GeneratorOutput`**: 生成器输出（prompt_token_ids, response_ids, rewards, loss_masks, stop_reasons 等）
- **`GeneratorInterface`**: 抽象基类，定义 `generate()` 方法

---

### 11. `generators/utils.py` — 生成器工具函数

**路径**: `skyrl/train/generators/utils.py`

**作用**: 提供生成器相关的工具函数。

**核心函数**:
- **`get_rollout_metrics()`**: 计算 rollout 统计指标（token 数量分布、奖励分布等）
- **`get_metrics_from_generator_output()`**: 计算 avg_score、pass@n、mean_positive_reward
- **`concatenate_generator_outputs()`**: 合并多个批次的生成器输出
- **`apply_overlong_filtering()`**: DAPO 超长过滤，对截断的响应将 loss_mask 全部置零
- **`prepare_generator_input()`**: 准备生成器输入，处理 n_samples_per_prompt 的展开
- **`encode_messages_subset()`**: 使用 "fixed base approach" 编码多轮对话中的消息子集，确保正确的 tokenization
- **`get_response_ids_and_loss_mask_from_messages()`**: 从多轮对话消息中提取 response_ids 和 loss_mask，正确处理 assistant/user 消息的掩码
- **`get_custom_chat_template()`**: 获取自定义 chat template（支持内置名称和文件路径）

---

### 12. `inference_engines/base.py` — 推理引擎接口

**路径**: `skyrl/backends/skyrl_train/inference_engines/base.py`

**作用**: 定义推理引擎的抽象接口。

**核心类型**:
- **`MessageType`**: `Dict[str, str]`，单条消息
- **`ConversationType`**: `List[MessageType]`，对话历史
- **`InferenceEngineInput`**: 推理输入（prompts 或 prompt_token_ids + sampling_params）
- **`InferenceEngineOutput`**: 推理输出（responses, response_ids, stop_reasons, response_logprobs）
- **`InferenceEngineInterface`**: 抽象基类，定义：
  - `generate()`: 批量生成
  - `sample()`: 单 prompt 多采样
  - `chat_completion()` / `completion()`: OpenAI 兼容 HTTP 端点
  - `wake_up()` / `sleep()`: 引擎休眠/唤醒（用于 colocate 模式下与训练交替）
  - `init_weight_update_communicator()` / `update_named_weights()`: 权重同步
  - `abort_generation()`: 中止生成（用于 in-flight 权重更新）

---

### 13. `inference_engine_client.py` — 推理引擎客户端

**路径**: `skyrl/backends/skyrl_train/inference_engines/inference_engine_client.py`

**作用**: 管理多个推理引擎实例的客户端，提供统一的接口。

**核心功能**:
- 将请求路由到多个引擎（支持 session_id 一致性哈希和随机负载均衡）
- 支持 HTTP 端点模式（启动 FastAPI 服务器）
- 支持 pause/resume generation（用于 in-flight 权重更新时暂停生成）
- `_generate_single_with_retry()`: 单请求重试机制，支持部分生成后中断再续
- `_chat_completion_with_retry()`: chat completion 的重试机制

---

### 14. `rate_limiter.py` — 速率限制器

**路径**: `skyrl/train/utils/rate_limiter.py`

**作用**: 控制 Harbor Trial 的提交速率和并发数。

**核心类**:
- **`RateLimiterConfig`**: 配置（enabled, trajectories_per_second, max_concurrency）
- **`NoOpRateLimiter`**: 无操作限制器
- **`AsyncRateLimiter`**: 基于 token bucket 算法的速率限制 + asyncio.Semaphore 的并发限制
- **`create_rate_limiter()`**: 工厂函数

---

### 15. `utils.py` — 训练工具函数

**路径**: `skyrl/train/utils/utils.py`

**作用**: 提供训练相关的工具函数。

**核心功能**:
- **`Timer`**: 计时上下文管理器（支持同步和异步）
- **`validate_batch_sizes()`**: 验证 batch size 配置的一致性
- **`validate_cfg()`**: 验证完整配置
- **`initialize_ray()`**: 初始化 Ray 集群

---

### 16. `qwen3_acc_thinking.jinja2` — Chat Template

**路径**: `skyrl/train/utils/templates/qwen3_acc_thinking.jinja2`

**作用**: Qwen3 模型的自定义 chat template，支持 thinking tokens 的累积。

**特点**:
- 基于 ChatML 格式（`<|im_start|>` / `<|im_end|>`）
- 支持工具调用（tool_call / tool_response）
- 支持 `enable_thinking` 参数控制是否启用思考模式
- 当 `enable_thinking=false` 时，自动插入空的 `<think>\n\n</think>` 块
- 实现了 "interleaved thinking"，即在多轮对话中累积思考内容，实现 on-policy 训练

---

## 三、核心训练流程总结

### 1. 数据准备阶段
`prepare_harbor_dataset.py` 从 HuggingFace 下载 CodeContests 数据集 → 解压为任务目录（每个目录包含 `instruction.md`）

### 2. 启动阶段
`run_codecontest.sh` → `main_harbor.py::main()` → 解析配置 → 初始化 Ray → 在 Ray remote 中启动 `HarborExp`

### 3. 初始化阶段
`HarborExp.__init__()` → 加载 tokenizer → 创建 `HarborTaskDataset` → 创建 Ray placement group

### 4. 训练器设置阶段
`_setup_trainer()` → 创建推理引擎（vLLM，8 个引擎，每个 1 GPU）→ 启动 HTTP 端点 → 创建 `HarborGenerator` → 创建 `RayPPOTrainer` → 构建 Policy/Ref Worker（FSDP2 分片）

### 5. 训练循环（每个 step）
1. 从数据集采样一个 batch（32 个 prompts）
2. 每个 prompt 生成 8 条轨迹（共 256 条）
3. 对每条轨迹：
   - 创建 Harbor Trial（terminus-2 Agent + Daytona 沙箱）
   - Agent 通过 LiteLLM 调用本地 vLLM 推理引擎
   - Agent 在沙箱中执行代码、与环境交互（最多 32 轮）
   - 验证器评估代码正确性，返回 reward
4. 收集所有轨迹的 (prompt_ids, response_ids, reward, loss_mask)
5. 处理失败实例（mask 掉整组）
6. 使用 GRPO 算法计算优势估计和策略梯度
7. 更新策略模型权重
8. 同步权重到推理引擎

### 6. 关键设计决策
- **Colocate 模式**: 训练和推理共享 GPU，通过 sleep/wake_up 交替使用
- **GRPO**: 不需要 Critic 模型，通过组内相对奖励计算优势
- **Dr. GRPO 参数**: `seq_mean_token_sum_norm` 损失归约，不使用 KL 损失，不按标准差归一化
- **Overlong Filtering**: 超长截断的轨迹不参与训练（loss_mask 全零）
- **速率限制**: 防止 Daytona 沙箱过载（5 tps, 32 并发）
- **Interleaved Thinking**: 通过自定义 chat template 实现思考 token 的累积
