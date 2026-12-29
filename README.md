# LingDT-Decision-Fast-1.0-Service

把 **LingDT-Decision-Fast-1.0** 部署为本地 HTTP 决策服务。业务系统向 `POST /v1/systemone` 提交一份数据和一组问题，即可按问题 ID 取回分类、是非概率和评分。

例如，一张工单写着「物流显示已签收，但我没有收到包裹」。一次请求可以同时判断：应该派给哪个团队、是否需要人工跟进、对用户的影响有多大。调用方直接读取 JSON 字段，不需要解析模型生成的自然语言。

[下载模型](model/README.markdown) · [服务原理与接口说明](service/README.md) · [请求示例](#请求示例)

## 为什么使用这个服务

- **简化接入**：官方 SGLang 插件接收 Token ID，返回决策向量。`service/` 负责分词、构造模型输入、批量推理和结果解码，客户端只需发送 JSON。
- **一次处理多个问题**：同一份 `state` 可同时用于分类、判断和评分。问题 ID 由调用方指定，方便直接对接工单分流、审核和智能体路由。
- **在自己的 GPU 上运行**：模型、分词器和推理后端都在同一个容器内。构建完成后可离线部署，业务请求无须调用外部模型 API。

| 题型 | 适用场景 | 主要返回值 |
| --- | --- | --- |
| `choice` | 从给定类别中选一项 | `choice`、`probabilities`、`confidence` |
| `noul`（别名 `bool`） | 判断某个条件是否成立 | `noul`，即肯定答案的概率 |
| `score` | 按有序等级评估严重程度、质量等 | `score`、`legend`、`probabilities`、`confidence` |

这是基于官方模型的第三方服务封装，提供 SystemOne 风格的文本决策接口。当前不提供聊天生成、图片推理或文本片段抽取接口。

## 项目结构

```text
LingDT-Decision-Fast-1.0-Service/
├── Dockerfile                # 安装推理环境，复制并校验模型与服务
├── requirements-service.txt  # Python 运行依赖
├── model/                    # 仓库只提供下载说明，模型文件下载到此处
├── service/                  # FastAPI、SystemOne 适配、启动与预热
└── tests/                    # 无需 GPU 和模型权重的单元测试
```

## Docker 部署

以下命令使用 Bash，在**仓库根目录**执行。目标环境为 Linux x86-64、Docker Buildx、NVIDIA Container Toolkit 和支持 CUDA 12.8 的 NVIDIA 驱动。当前镜像针对 `sm_89`（例如 RTX 4090）检查 CUDA 内核。实际显存需求取决于输入长度和并发量。

### 1. 获取代码和模型

```bash
git clone https://github.com/eqeqeqr/LingDT-Decision-Fast-1.0-Service.git
cd LingDT-Decision-Fast-1.0-Service
```

按 [模型下载说明](model/README.markdown) 从 **ModelScope 或 Hugging Face 二选一**，将完整 BF16 模型下载到 `./model/`。权重约 15.8 GB，另需为 CUDA、PyTorch、构建缓存和最终镜像预留空间。

```bash
python3 service/verify_model.py ./model
```

出现 `model verification OK` 后再构建。脚本检查六个权重文件的大小和 SHA-256、权重索引及分词器编码契约。`model/config.json` 和 `model/sglang_decision.py` 应直接存在，不能多套一层模型目录。

### 2. 构建镜像

```bash
docker buildx build --platform linux/amd64 --load \
  --progress plain -t lingdt-decision-fast-1.0:latest .
```

Dockerfile 将 `model/` 复制到 `/opt/model/`、`service/` 复制到 `/opt/service/`。模型随镜像部署，运行时无需再次挂载权重。构建过程还会检查原生库依赖、CUDA 编译工具链、模型插件和分词器。

### 3. 启动服务

以下示例使用宿主机第 0 张 GPU，只向宿主机本地发布 `8011`：

```bash
docker run -d \
  --name lingdt-decision-fast \
  --gpus '"device=0"' \
  --shm-size 32g \
  --mount source=lingdt-flashinfer-cache,target=/root/.cache/flashinfer \
  --mount source=lingdt-triton-cache,target=/root/.triton \
  --restart unless-stopped \
  -p 127.0.0.1:8011:8011 \
  lingdt-decision-fast-1.0:latest
```

使用其他 GPU 时修改 `device=0`。如需局域网访问，把 `127.0.0.1` 换成宿主机的内网 IP。接口本身不校验 API Key，SGLang 的 `30000` 端口只在容器内部使用。

### 4. 确认就绪

```bash
docker logs --tail 100 lingdt-decision-fast
curl -fsS http://127.0.0.1:8011/health
curl -fsS http://127.0.0.1:8011/v1/models
```

首次启动可能需要编译 GPU 内核。容器先启动 SGLang，再执行短输入、长输入和多问题预热，全部完成后才监听 `8011`。健康接口返回 HTTP 200 且 `backend_ready` 为 `true` 时即可调用。

## 请求示例

```bash
curl --fail-with-body http://127.0.0.1:8011/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": {"message": "物流显示已签收，但我没有收到包裹。"},
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "应该由哪个团队处理？",
        "criteria": {"delivery": "物流配送", "billing": "支付退款", "other": "其他问题"}
      },
      "follow_up": {
        "type": "noul",
        "instructions": "是否需要人工跟进？"
      },
      "impact": {
        "type": "score",
        "instructions": "对用户的影响有多大？",
        "criteria": ["轻微", "一般", "严重"]
      }
    }
  }'
```

响应示意（数值仅用于说明字段含义）：

```json
{
  "answers": {
    "route": {
      "type": "choice",
      "choice": "delivery",
      "confidence": 0.94,
      "probabilities": {"delivery": 0.96, "billing": 0.03, "other": 0.01}
    },
    "follow_up": {"type": "noul", "noul": 0.92},
    "impact": {
      "type": "score",
      "score": 1.1,
      "confidence": 0.55,
      "legend": {"0": "轻微", "1": "一般", "2": "严重"},
      "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2}
    }
  },
  "usage": {"input_tokens": 120, "output_tokens": 0},
  "model": "lingdt-decision-fast-1.0",
  "latency_ms": 85.2
}
```

`score` 是从 0 开始的等级索引的概率加权平均数。上例中 `0 × 0.1 + 1 × 0.7 + 2 × 0.2 = 1.1`。完整输入规则、置信度解释和错误处理见 [服务说明](service/README.md)。

## 运行参数与排查

在 `docker run` 的镜像名前用 `-e 变量名=值` 传入。修改运行参数后重新创建容器即可。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MAX_INPUT_TOKENS` | `16384` | 单题完整编码长度上限，同时传给 SGLang |
| `MAX_QUESTIONS` | `128` | 单次请求最多问题数 |
| `SGLANG_MEM_FRACTION_STATIC` | `0.85` | SGLang 静态显存占比 |
| `SGLANG_ATTENTION_BACKEND` | `torch_native` | SGLang 注意力后端 |
| `SGLANG_STARTUP_TIMEOUT` | `900` | 等待后端就绪的秒数 |
| `SGLANG_WARMUP_TIMEOUT` | `1800` | 三组预热共用的超时秒数 |
| `BACKEND_TIMEOUT_SECONDS` | `600` | 服务调用推理后端的超时秒数 |

- **缺少模型文件或校验不通过**：检查下载目录和模型版本。只有 Git LFS 指针文件无法启动。
- **启动阶段无法访问 8011**：先看 `docker logs -f lingdt-decision-fast`，确认后端加载和三组预热是否完成。两个命名卷用于复用编译缓存。
- **预热或长输入时显存不足**：可尝试 `-e SGLANG_MEM_FRACTION_STATIC=0.75`，并按目标 GPU 实测缩短输入、减少并发。长度上限不代表显存保证。

## 离线部署

在构建机器上导出镜像，将文件传到目标服务器，再执行加载和上述启动命令。导出的镜像包含模型权重。

```bash
# 构建机器
docker save -o lingdt-decision-fast-1.0.tar lingdt-decision-fast-1.0:latest

# 目标服务器
docker load -i lingdt-decision-fast-1.0.tar
```

## 本地测试

使用 Python 3.11 或更新版本。在独立 Python 环境中执行：

```bash
python3 -m pip install "fastapi>=0.115,<1" "httpx>=0.27,<1"
python3 -m unittest discover -s tests -v
```

单元测试使用模拟推理结果，覆盖请求解析、编码、批处理、解码和错误响应。真实 GPU 推理由容器启动预热验证。
