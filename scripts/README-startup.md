# KW 合规服务启动入口

所有旧启动脚本现在只是统一控制器的兼容入口。没有参数时只显示 `plan`，不会隐式启动。

## 代码目录与运行资源目录

- `RUNTIME_ROOT`（兼容 `PROJECT`）：虚拟环境、`.env`、模型、历史产物及任务数据库所在目录，KW默认主项目 `/data/kw/compliance-checker`。
- `CODE_ROOT`：实际加载的业务源码；默认是脚本所在项目。控制器使用 uvicorn `--app-dir` 选择源码，并保持 cwd 在 RUNTIME_ROOT，使原 `.env` 继续可用。
- OCR、视觉安全及启动脚本修正已合并到 `main`。主项目切到 `main` 后，默认直接加载主项目源码；隔离工作区保留作追溯，不再是必需的启动来源。

KW主项目启动命令如下。若当前shell曾设置旧隔离目录，请先覆盖 `CODE_ROOT`：

```bash
cd /data/kw/compliance-checker
export CODE_ROOT=/data/kw/compliance-checker
bash scripts/start_compliance_stack.sh plan
bash scripts/start_compliance_stack.sh check
bash scripts/start_compliance_stack.sh start
```

`check` 只检查本地路径、配置和所选源码特征，不连接服务、不导入模型、不启动进程。
`plan` 显示拟用路径、服务、端口、GPU和非敏感环境配置，不写状态。
**只有最后的 `start` 才实际启动服务。**代码合并、进程部署、检测/脱敏验收是不同状态；以对应部署报告为准。

如保留了旧启动器管理的OCR、ASR、Guard等就绪模型实例，显式复用它们：

```bash
bash scripts/start_compliance_stack.sh start --reuse-existing
# 此后重启本控制器拥有的四个业务API，保留模型实例
bash scripts/start_compliance_stack.sh restart --reuse-existing
```

`--reuse-existing` 不会接管或停止外部模型进程。Qwen3.5由外部提供；未启动时不能进行依赖它的业务验收，不能据网关health或图片readiness声称推理可用。

## 启动范围

| 入口/参数 | 范围 |
| --- | --- |
| `start_compliance_stack.sh start` | 文本、音频、图片、视频及受管理依赖 |
| `start_picture_local_stack.sh start` | 图片、文字API、OCR、SAM3、CPU细框worker及对应依赖 |
| `start_text_8200_stack.sh start` | PII、Guard、文本API；8200只复用 |
| `start_text_local_stack.sh start` | 同上；不再尝试启动另一套Qwen |
| `start_audio_local_stack.sh start` | 文本依赖、ASR、音频API |
| `start_video_compliance_stack.sh start` | 完整多模态栈，含8219视频适配器 |
| `start_sam3_api.sh start` | SAM3 |
| `start_paddleocr_vl_serving.sh start` | OCR vLLM和PaddleX两层服务 |
| `start_ocr_finebox.sh start` | 独立CPU细框worker |

配置统一在 `scripts/compliance_stack_config.json`。脚本不安装依赖、不下载模型。
原端口保留：5002、8212、8215、8216、8217、8218、8219、19011、19001、19002、19012、19003。

## GPU、模型与速度配置

- SAM3：**物理 GPU2**；其余GPU组件（Guard、ASR、OCR、图片进程）：**物理 GPU3**。
- PII、CPU细框worker、编排API等不额外占用CUDA设备。
- 细框worker：PP-OCRv5 mobile recognition，CPU、2线程、nice=10。配置保留了服务器现有本地权重位置；若移动权重，显式覆盖 `OCR_FINEBOX_MODEL_DIR`，并保留同目录上层的原始tar校验包。缺失时失败，不自动下载。
- 保留现用 ASR 0.12、Guard 0.08显存预算，384视觉token上限、768 OCR token上限、共享Qwen并发1、SAM图像特征缓存、视频4fps/分析1fps/并发2/clip最多4帧等已有设置。
- COMPLIANCE_TASK_DB和COMPLIANCE_RESOURCE_DIR指向运行目录原有任务数据库/共享许可目录，避免选择隔离源码后意外建立第二套共享预算或丢失历史记录。
- 配置中已有环境项可由显式同名环境变量覆盖。端口/host/服务清单由JSON配置统一管理；主GPU映射受校验约束。

## 外部共享服务与真实可用性

**永远不管理/启停：8200 Qwen、23000前端、8081平台后端、8300清洗服务。**受管理配置不能把这些端口冒充自己的服务。

启动前只读检查Qwen gateway健康；它不代表下游推理可用。需要时由用户显式选择一个8-token推理探测：

```bash
bash scripts/start_compliance_stack.sh start --probe-qwen
```

若接口需要认证，事先在当前环境提供 `QWEN35_API_KEY` 或 `COMPLIANCE_LOCAL_COMPLIANCE_API_KEY`，不要把凭据写进命令参数、提交或日志。脚本不会输出认证内容。

PII现有服务没有 `/health`；通过OpenAPI中存在 `/analyze` 检查接口能力，不代表模型推理验收。SAM3由启动器对自己新建的进程执行warmup，并要求 `/ready` 与 `/v1/sam3/box-detect` 能力存在。细框用UDS `/ready`，ASR用 `/ready`；四个合规API健康为 `/api/v1/health`。图片另查 `/api/v1/readiness`。这些检查不是枪图定位或脱敏正确性的实际验收。

## 现有进程与安全切换

- 已被本控制器启动且源码/配置未变的服务，重复 `start` 会复用。
- **旧脚本、其他用户或其他启动器的进程不会被自动接管、停止或按端口杀掉。**默认检测到占用，在启动/停止任何本次服务前失败，需先安排旧实例的明确切换。不能对现有旧实例直接声称一条restart命令就能安全完成迁移。
- `--reuse-existing` 是显式允许复用就绪的既有端点；不会写入所有权或随后停止它们，并明确提示其实际源码版本未核验。SAM3缺少box-detect时仍拒绝复用。此选项不证明所有新代码生效。
- 不使用pkill或tmux全局清理。停止必须验证UID、PID启动时刻、唯一实例标记及独立进程组成员。
- 日志按时间新增；不清空历史检测产物、数据库、缓存或旧PID文件。只清理本控制器记录且已退出、inode/UID相符的Unix socket，不删除不明socket或普通文件。
- 新建组件启动失败只清理自己刚建的进程组，前面成功的组件保留，可通过status/logs诊断。整体启动前会检查未管理端口冲突，避免盲目部分启动。
- 状态目录默认 `RUNTIME_ROOT/tmp/compliance-stack-v2`；并发生命周期操作由文件锁串行。

## 常用命令

先设置上面的CODE_ROOT；下列命令均从主项目执行：

```bash
# 只读状态与日志位置；status不会触发模型warmup或业务检测
bash scripts/start_compliance_stack.sh status
bash scripts/start_compliance_stack.sh logs --service picture

# 默认停止/重启本控制器拥有的业务API，保留模型等依赖
bash scripts/start_compliance_stack.sh stop
bash scripts/start_compliance_stack.sh restart

# 明确包含本控制器拥有的模型依赖；仍绝不处理外部/未管理进程
bash scripts/start_compliance_stack.sh stop --with-dependencies
bash scripts/start_compliance_stack.sh restart --with-dependencies
```

单独的SAM3/OCR/细框入口，其 `stop` 已明确针对该组件，故会停止该入口拥有的对应依赖，无需另加flag。`--timeout` 是单组件就绪等待上限，默认900秒。

旧的 `SESSION`、`ATTACH`、`STOP_DEPENDENCIES` 等tmux编排变量不再控制新流程；使用 `--profile`、`logs`、`--with-dependencies`。原脚本名保留，不保留其危险的端口清理行为。
