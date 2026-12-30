# KW 合规系统全套启停

从 kw 账户执行。无需先设置 CODE_ROOT、RUNTIME_ROOT，也无需附加复用/依赖开关。

```bash
cd /data/kw/compliance-checker

# 无参数即启动全套；已有且通过核验、就绪的本项目实例会复用
bash scripts/start_compliance_stack.sh
# 等价显式写法
bash scripts/start_compliance_stack.sh start

# 停止全套合规API和模型依赖
bash scripts/start_compliance_stack.sh stop

# 停止全套，再按依赖顺序重新启动；更新源码/配置后用这个命令
bash scripts/start_compliance_stack.sh restart

# 只读查看状态、日志位置或完整重启计划
bash scripts/start_compliance_stack.sh status
bash scripts/start_compliance_stack.sh logs
bash scripts/start_compliance_stack.sh plan --operation restart
```

**本次脚本更新本身不等于执行重启。** start不偷偷重启已有进程；已管理实例源码/配置发生变化时会要求使用restart，避免把磁盘代码更新说成运行代码更新。

## 为每个 GPU 服务指定物理卡

使用可重复的 `--gpu 服务名=物理GPU编号` 参数。编号与 `nvidia-smi` 的 GPU index 一致，支持 0、1、2、3 等非负编号；每个进程仅选一张卡，不接受 `cuda:0`、`cpu` 或 `0,1` 列表。无需 export、修改 `.env` 或改 JSON。

| 参数中的服务名 | 组件 | 默认物理GPU |
| --- | --- | --- |
| `guard-vllm` | Guard 模型，8212 | 1 |
| `ocr-vllm` | OCR 模型，8216 | 1 |
| `ocr-api` | OCR 流水线 API，8217 | 1 |
| `sam3` | SAM3，8218 | 2 |
| `picture` | 图片 API，19012 | 1 |
| `asr` | Qwen3-ASR 和 Qwen3-ForcedAligner，19011 | 1 |

例如，显式指定六个组件（将等号后的编号替换成目标物理卡）：

```bash
bash scripts/start_compliance_stack.sh start \
  --gpu guard-vllm=1 \
  --gpu ocr-vllm=1 \
  --gpu ocr-api=1 \
  --gpu sam3=2 \
  --gpu picture=1 \
  --gpu asr=1
```

未指定的组件保留默认卡。`--gpu all=编号` 可以统一设置本次 profile 内的所有 GPU 组件，然后用服务级参数例外覆盖；服务级参数始终优先，与两者书写顺序无关：

```bash
# 示例：所有 GPU 组件用物理GPU1，SAM3例外用物理GPU2
bash scripts/start_compliance_stack.sh start --gpu all=1 --gpu sam3=2

# 仅查看这个分配及现有实例，完全不启停服务
bash scripts/start_compliance_stack.sh plan --operation restart --gpu all=1 --gpu sam3=2

# 已运行时，要换卡必须显式完整重启；会停止本项目13个组件再按新分配启动
bash scripts/start_compliance_stack.sh restart --gpu all=1 --gpu sam3=2
```

注意：

- `start` 不迁移已有进程。现有 GPU 不同会在本轮启动任何组件前报错，要求显式 `restart`，或先 `stop` 再带新参数 `start`；不能把旧卡实例复用成换卡成功。
- 参数仅对本次命令有效，不改写默认 JSON。自定义选卡后，后续启动/重启要重复相应参数；无参数仍采用默认 SAM3=2、其他GPU组件=1。
- `stop` 不需要重复选卡参数：通过已验证的进程记录及实际旧卡安全停止；`status` 显示当前实际卡，`plan` 同时显示目标分配与已识别实例的实际卡。
- `start`/`restart` 在启动或停止任何组件前，用只读 `nvidia-smi` 核对所选编号是否存在。不存在、重复指定同一服务、拼错服务名或向 CPU/受保护服务指定 GPU 都会拒绝；局部 profile 也拒绝不属于其范围的服务名。
- GPU 存在不等于显存足够。不会自动换卡、驱逐其他用户进程或改显存/token/并发预算。显存不足仍按启动失败记录日志，不假装成功。
- 七个 CPU 组件（含细框 worker、Guard 适配器、视频适配器）不会因 `all=` 变为 GPU 服务；8200、23000、8081、8300 仍然排除。
- 控制器对 GPU 组件固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，统一生成 `CUDA_VISIBLE_DEVICES` 并同步 `SAM3_GPU`、`PICTURE_GPU`、`QWEN3GUARD_GPU` 等别名，避免旧环境变量与选卡冲突。进程内部的 `cuda:0` / `gpu:0` 是所选物理卡的逻辑编号，不能改成物理编号。
- 各局部包装脚本也转发 `--gpu` 参数，例如 `bash scripts/start_sam3_api.sh start --gpu sam3=2`。始终把 `start`/`restart` 等操作名放在参数前。

## 全套范围

| 组件 | 端口/通道 | 默认运行位置 |
| --- | --- | --- |
| PII隐私识别 | 5002 | CPU |
| Qwen3Guard模型 / 适配器 | 8212 / 8215 | 模型物理GPU1 / 适配器CPU |
| 文本合规API | 19002 | CPU |
| PaddleOCR-VL模型 / 流水线API | 8216 / 8217 | 物理GPU1 |
| SAM3 | 8218 | **物理GPU2** |
| OCR细框worker | 项目tmp目录的Unix socket | CPU，2线程、nice=10 |
| 图片合规API | 19012 | 物理GPU1 |
| ASR | 19011 | 物理GPU1 |
| 音频合规API | 19001 | CPU |
| 视频Qwen适配器 | 8219 | CPU，转发到外部Qwen |
| 视频合规API | 19003 | CPU |

共13个组件。8219只是本项目适配器，不是8200外部Qwen服务。

**始终排除、不启停：8200 Qwen、23000前端、8081平台后端、8300清洗服务。** 不因为某个进程属于kw账户，就停止同账户的其他项目。

## 已有实例与安全停止

- 本控制器创建的实例以UID、PID启动ticks、独立session/group和唯一实例标记验证。
- 旧启动器的实例自动核验：端点PID、kw账户、项目cwd、虚拟环境解释器、精确模型/模块/配置参数、GPU映射及子进程关系。核验通过才复用或停止。
- vLLM子进程可能重写进程标题，使/proc/environ不再显示实例标记；此时使用可信根进程的已验证PID树停止，而不按整个进程组停止。就绪后保存子进程身份，用于识别后续孤儿worker；无法核验的残留明确拒绝，不假装它已退出。
- 旧实例只记录核验证据，**不冒充新控制器创建的独立进程组**。完整stop/restart可按精确pidfd停止其已验证的PID树。
- 旧OCR组件曾共享PGID，禁止按该组停止；不使用全局pkill、按用户清空进程或tmux全局清理。
- 归属不明、其他用户、错误模块/目录、保护服务或有歧义的端口占用：在本次生命周期操作前拒绝，不自动清理。
- 停机前读取原任务数据库；有queued/running任务时拒绝stop/restart，待任务结束再执行，不强行清空队列。
- 完整停机先关闭四个业务API，再按反向依赖顺序停止模型；切换期间请勿提交新任务（脚本不会关闭受保护前端）。
- 先正常SIGTERM；超时才对仍满足原身份校验的目标升级SIGKILL。旧实例通过Linux pidfd发送信号，避免PID复用误杀。Python缺少封装时，用标准库ctypes及本机syscall头文件调用同一内核接口；不安装依赖，不退化成不安全的按PID发送。停止前先对启动器自身做无信号投递的能力检查，失败则不停止任何服务。记录中已退出的PID不会成为停止替代进程的依据。
- Unix socket仅在记录证明属于已核验的旧实例/本控制器实例、inode未更换且确认无活跃服务时清理；未知socket或普通文件不删除。

完整冷启动会重新加载OCR、ASR、Guard、PII、SAM3、细框权重，比复用耗时更长。失败会给出组件和日志位置；不会把其他服务一并清理或宣称完整成功。

## 外部Qwen与验收边界

默认只检查8200网关health：不可达时警告，但不阻止本项目自身组件启动；不会尝试启动或修复外部Qwen。网关health成功也不证明Qwen3.5下游推理可用。

确需让启动前验证Qwen推理时，可显式选择：

```bash
bash scripts/start_compliance_stack.sh start --probe-qwen
```

该选项会发送一次8-token探测，失败则在生命周期操作前停止。认证从环境读取，不输出凭据。不选它就不会发起Qwen推理探测。

SAM3启动执行自身warmup，并要求/ready和/v1/sam3/box-detect能力；ASR用/ready，细框用UDS /ready。PII没有/health，检查OpenAPI中/analyze存在。四个合规API使用/api/v1/health，图片另查/api/v1/readiness。

**进程、端点、文件就绪不是检测正确或脱敏正确的验收。** Qwen未启动时不能声称完整合规业务可用；实际图片定位、OCR命中选择及脱敏产物需另行验证。

## 默认目录与资源预算

- 源码和运行资源默认均为脚本所在项目。保留原.venv/.venvs、模型、.env、历史产物、数据库及共享许可目录，不复制模型、不安装依赖、不下载权重。
- `COMPLIANCE_TASK_DB` 和 `COMPLIANCE_RESOURCE_DIR` 指向原运行目录。默认按 8200 网关单并发运行，四个模态共享 `COMPLIANCE_RESOURCE_QWEN_CONCURRENCY=1`。文本各阶段的实际线程数受该总上限和 `COMPLIANCE_LLM_MAX_CONCURRENCY` 共同限制。图片和视频还共享 `COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY=1`。调整总上限前先排空任务并统一重启调用方。
- 文本与音频转写共用文本服务。启动脚本默认设置 `COMPLIANCE_LOCAL_PRIVACY_FRAGMENT_BATCH_SIZE=4`，在一次 Qwen 请求中最多裁决同一文档的 4 个强隐私标识符。未成年人信息、需单独判断的隐私、内容安全片段和自定义裁决提示词均逐条处理。响应缺项、重复或不合规则时逐条重试对应片段。设为 `1` 可恢复全部逐条裁决。
- 全套、视频和音频入口通过 `QWEN3ASR_RISK_ALIGNER` 指定 `/nas/Users/kw/models/Qwen/Qwen3-ForcedAligner-0.6B`。启动前检查模型文件，ASR 的 `/ready` 在同一张 GPU 加载转写和对齐模型，返回 `risk_aligner` 和 `risk_aligner_loaded`。音频和视频的 `COMPLIANCE_AUDIO_RISK_ALIGNMENT_ENABLED=true` 使 `/align` 仅处理命中风险的时间窗。
- Presidio 和 Qwen3Guard 可与文档上下文生成同时执行。独立的 ASR 服务按原有时间边界每批推理最多 4 段，设置 `QWEN3ASR_MAX_INFERENCE_BATCH_SIZE=1` 可恢复逐段推理。
- 保留SAM3图像缓存/BF16配置，Guard显存0.08、现有max-num-seqs=8，ASR显存0.12及其token上限、图片384视觉token/768 OCR token、视频采样及并发预算。
- 细框使用既有PP-OCRv5 mobile本地权重与校验包，CPU2线程；模型路径在JSON中保留现址。
- 配置统一为scripts/compliance_stack_config.json。高级场景仍可覆盖CODE_ROOT/RUNTIME_ROOT/PROJECT，但普通主目录启动不需要export。
- 生命周期状态和日志位于tmp/compliance-stack-v2，操作由文件锁串行；状态文件不是单独的停止授权。

旧--reuse-existing参数保留兼容但不再必需，也不能绕过归属核验。整套入口的stop/restart默认已包含依赖，--with-dependencies仅兼容旧命令。

旧start_video_compliance_stack.sh也指向全套入口。其他文本/图片/音频/单模型包装脚本保留各自profile；要操作全系统请统一使用start_compliance_stack.sh，避免混用局部停止方式。局部API profile的默认stop仍保留共享模型，显式--with-dependencies才扩大其停止范围。


## 音频报告与受控回听

- 音频服务默认开启风险词对齐和静音渲染。转写的原文与证据坐标保存在 `transcript_views[].original_text`，规范转写为 `display_text`。`normalization_spans` 以 Unicode 码点表示原文及展示文本的左闭右开区间，回听时间保持原值。
- 单文件静音预览仅在每个计划区间均有可靠定位，且 WAV 采样校验通过后提供。同机平台通过 `GET /api/v1/result/{task_id}/redacted-audio` 获取。无文件、区间不完整、时间粗估或原样复制时不提供预览。预览用于复核，最终交付仍需遵守治理决策。
- 教育场景、标准严格度和空策略说明沿用默认事件定位。自定义策略、非默认设置或未识别的配置项保留独立裁决路径。无法定位到原文的证据仍标记降级并提示复核。
