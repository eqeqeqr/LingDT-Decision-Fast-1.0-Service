# service：LingDT 的 SystemOne HTTP 适配层

应用通常关心「交给哪个团队」「是否升级」「严重程度是多少」。LingDT 的 SGLang 插件则需要按特定顺序排列的 Token ID，并通过 `/encode` 返回数字向量。本目录负责在两种表示之间转换，让不同业务应用复用同一个模型服务。

如果你要部署服务，从 [根目录部署指南](../README.md) 开始。如果你要接入业务代码，只需调用 `POST /v1/systemone`。

## 从请求到答案

```text
业务系统 ── POST /v1/systemone ──► FastAPI :8011
                                    │
                              解析问题、分词、组批
                                    │
                              POST /encode
                                    ▼
                          SGLang 127.0.0.1:30000
                                    │
                           LingDT 返回各选项分数
                                    │
业务系统 ◄── answers[问题 ID] ── 概率归一化与结果解码
```

每个问题单独编码一行，携带同一份 `state` 和该题的选项。多行通过一次批量请求提交给后端。只有一个选项的 `choice` 直接返回该选项，概率与置信度均为 1，不占用推理行。

## 对外接口

| 方法与路径 | 用途 |
| --- | --- |
| `POST /v1/systemone` | 提交一个或多个问题，按原问题 ID 返回结果 |
| `GET /health`、`GET /v1/health` | 检查 SGLang 可用性；就绪返回 200，否则返回 503 |
| `GET /v1/models` | 查看当前容器提供的模型名、描述和发布日期 |

容器固定加载一套权重。模型名来自服务配置，调用方只需传入 `state` 和 `questions`。接口不会根据请求中的 `model` 切换权重。

### 请求约定

- `state`：共享上下文，可以是文本、对象或数组。结构化数据会被序列化后编码。
- `questions`：非空对象，键为业务自定义的问题 ID。默认最多 128 题；每题分别检查长度，包含上下文、指令、候选项和控制标记。
- 每题通过 `type`、`instructions`、`criteria` 描述。`instructions` 也可以写成 `question`，`criteria` 也可以写成 `options`。
- 本服务只处理文本。传入非空 `images` 列表会返回 HTTP 422。

| 题型 | 输入 | 如何读取答案 |
| --- | --- | --- |
| `choice` | 必须提供指令；`criteria` 为选项名到描述的映射，或选项列表，1–255 项 | `choice` 是得分最高的选项名；`probabilities` 是各选项的概率 |
| `noul` / `bool` | 建议用明确的是非问句；可用 `{"true":"满足条件","false":"不满足条件"}` 描述两种结果 | 统一返回 `type: "noul"`，`noul` 为肯定概率，取值 0–1 |
| `score` | 必须提供指令；推荐使用从低到高的 2–10 个等级描述组成的数组，也支持数字键映射 | `score` 为从 0 开始的等级索引期望，`legend` 给出索引和等级说明 |

`choice` 和 `score` 的 `confidence` 不是原始选项概率。分类置信度比较最高概率和均匀分布；评分置信度衡量概率是否集中在最可能的等级附近。业务阈值应根据自己的标注数据确定。

### 错误处理

读取响应头 `x-typesafe-request-id` 可获得本次请求 ID。错误体包含 `error` 和 `detail`；`detail[0].loc` 指出有问题的字段或后端。

| HTTP 状态 | 常见原因 |
| --- | --- |
| `400` | JSON 格式错误、`questions` 缺失或结构错误 |
| `422` | 题型无效、选项数量不合规、输入超长或传入图片 |
| `502` / `503` | 后端拒绝请求、返回向量与题目不匹配、后端不可达或 GPU 异常 |
| `504` | 推理请求超时 |

## 代码导览

| 文件 | 责任 |
| --- | --- |
| [app.py](app.py) | HTTP 路由、请求 ID、生命周期和错误响应 |
| [systemone.py](systemone.py) | 解析 `state` 和题型，整理选项和评分等级 |
| [adapter.py](adapter.py) | 编排多题请求，把推理行与问题 ID 对应起来 |
| [lingdt_backend.py](lingdt_backend.py) | 加载分词器、处理控制标记、组装 Token ID 并调用 SGLang |
| [scoring.py](scoring.py) | 解码决策向量，计算概率、评分和置信度 |
| [errors.py](errors.py) | 定义输入和后端错误 |
| [entrypoint.sh](entrypoint.sh) | 管理 SGLang 与 FastAPI 的启动顺序和退出清理 |
| [wait_for_backend.py](wait_for_backend.py)、[warmup_backend.py](warmup_backend.py) | 等待后端就绪并验证短输入、长输入和多题批处理 |
| [verify_model.py](verify_model.py)、[verify_runtime.py](verify_runtime.py)、[verify_sgl_kernel.py](verify_sgl_kernel.py) | 分别检查模型文件、运行时接口和 CUDA 内核依赖 |

Docker 中工作目录为 `/opt`，Python 包位于 `/opt/service`，模型文件位于 `/opt/model`。入口脚本会执行 `service.wait_for_backend`、`service.warmup_backend`，再用 Uvicorn 启动 `service.app:app`。两个常驻进程中任意一个退出，入口脚本都会清理另一个进程。
