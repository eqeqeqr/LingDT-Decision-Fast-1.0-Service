# 下载 LingDT-Decision-Fast-1.0 模型

本仓库只提供服务代码和下载说明。请下载官方 **BF16** 版本，包含四个主权重分片、两个任务头、分词器和模型实现。六个权重文件共 15,794,303,004 字节（约 15.8 GB）。FP8、INT8、INT4 和 GGUF 版本不适用本项目的权重校验。

从下面两个来源中选择一个。在**项目根目录**（与 `Dockerfile` 同级）执行，下载目标是 `./model`，不要在 `model/` 中再次创建同名子目录。

## 方式一：ModelScope

[antdigital/LingDT-Decision-Fast-1.0](https://www.modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.0)

```bash
python3 -m pip install -U modelscope
modelscope download --model antdigital/LingDT-Decision-Fast-1.0 --revision master --local_dir ./model
```

## 方式二：Hugging Face

[antdigital-ai/LingDT-Decision-Fast-1.0](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.0)

以下命令固定到与本项目校验值匹配的版本：

```bash
python3 -m pip install -U huggingface_hub
hf download antdigital-ai/LingDT-Decision-Fast-1.0 --revision 2c3351c8f5885db94f6f6994be5b939fcde5e488 --local-dir ./model
```

## 检查文件

下载后的关键路径如下（节选）：

```text
model/
├── config.json
├── tokenizer.json
├── encoding_contract.json
├── sglang_decision.py
├── hf_decision_head.py
├── model.safetensors.index.json
├── model-00001-of-00004.safetensors
├── model-00002-of-00004.safetensors
├── model-00003-of-00004.safetensors
├── model-00004-of-00004.safetensors
├── decision_head.safetensors
└── span_head.safetensors
```

在项目根目录运行：

```bash
python3 service/verify_model.py ./model
```

校验无需 GPU，会完整读取六个权重文件。看到 `model verification OK` 后即可继续 [构建和启动服务](../README.md#docker-部署)。若下载中断，使用同一来源重新执行下载命令。若文件齐全但校验失败，请核对模型版本和下载目录，避免混用不同版本的文件。

模型的使用和分发条件以所选来源的官方模型页为准。
