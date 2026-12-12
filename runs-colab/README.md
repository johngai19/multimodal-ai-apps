# Colab Notebook 备制清单（John 2026-12-07 09:41 总路线定版）

第 5–7 本全部大模型实测改走 Google Colab（Mac mini 的 Chrome 打开），理由：读者没有 GPU 主机，书里的路线必须让读者能照着复现。本目录的 notebook 只备制、不执行。

前置（每个 notebook 顶部亦有说明）：Colab 运行时选 GPU（T4 即可，另有注明的除外）；把本书 `code/assets/` 上传到 Colab（或挂载 Google Drive），按各 notebook 顶部的 `ASSETS` 指到该目录；按顺序执行代码格。

## Notebook 清单（按新 24 章章号）

| Notebook | 章 | 内容 | 档位 | 预期产出 |
|---|---|---|---|---|
| ch02-vlm-nameplate.ipynb | 2 | Qwen3-VL-4B 4bit：铭牌自由描述＋JSON 约束提取（6 张） | T4 免费 | 6/6 可解析，字段准确率 1.0 |
| ch03-vlm-batch.ipynb | 3 | 同模型批量推理＋JSON Schema 校验＋失败重试（8 图） | T4 免费 | 8/8 一次通过，字段准确率 1.0 |
| ch04-vlm-documents.ipynb | 4 | VLM 表格提取＋Notes 问答＋UI 截图字段 | T4 免费 | 表格 4 行＋UI 字段正确读出 |
| ch05-ocr-nameplates.ipynb | 5 | PaddleOCR PP-OCRv6：6 铭牌＋文档＋UI 共 8 图 | T4 免费 | 铭牌全文逐字一致，6/6 CER=0 |
| ch06-yolo-detection.ipynb | 6 | YOLOv8n COCO 预训练：3 张合成面板图检测 | T4 免费 | 3/3 零检测（真实结果）；生成图对照触发误检 |
| ch07-ocr-paddleocr.ipynb | 7 | 生产案例一 OCR 路线：PaddleOCR＋字段抽取 | T4 免费 | 6 铭牌字段全对 |
| ch08-clip-retrieval.ipynb | 8 | open-clip ViT-B-32：9 图 9 文案双向检索 | T4 免费 | 图→文 recall@1/3/5 ≈ 0.778/0.889/1.0 |
| ch09-asr-whisper.ipynb | 9 | Kokoro 合成 5 条语音＋faster-whisper large-v3 转写＋词表后处理 | T4 免费 | EN 逐字全对；ZH CER 约 0.13–0.16 |
| ch10-asr-adapt.ipynb | 10 | ASR 领域适配三组对照（基线／偏置／校正） | T4 免费 | 误差逐级下降 |
| ch11-tts-latency.ipynb | 11 | Kokoro 流式分块延迟测量 | T4 免费 | 4 块，首块约 0.8 秒，RTF 约 0.07 |
| ch12-voice-loop.ipynb | 12 | 本地 ASR→理解→Kokoro TTS 语音问答闭环 | T4 免费 | 转写全对，回答音频可试听 |
| ch13-image-gen.ipynb | 13 | Qwen-Image-2.1 托管接口 文生图＋指令编辑 | CPU 运行时 | 产物图＋结果记录 JSON（任务状态与 SHA-256） |
| ch14-controllable-gen.ipynb | 14 | 基准图＋Canny 边缘提取＋指令编辑批量状态改写 | CPU 运行时 | 基准图、边缘图、状态变体图与逐件记录 |
| ch15-video-understanding.ipynb | 15 | 合成 9 秒短片→抽帧→VLM 逐帧描述→摘要 | T4 免费 | 抽帧 3 张，描述正确读出字幕与部件 |
| ch19-quant-compare.ipynb | 19 | Whisper int8/float16＋VLM 4bit/bf16 量化对照 | 见注 | int8/4bit 在 T4 可跑；**bf16 的 VLM 档约 9GB 显存，需 Colab Pro（L4/A100）** |
| ch20-latency-breakdown.ipynb | 20 | 巡检管线分环节延迟测量 | T4 免费 | 合计约 51 秒（各环节见 notebook 末尾） |
| ch21-safety-checks.ipynb | 21 | 图内注入＋detoxify 筛查＋CLIP 零样本风险分类 | T4 免费 | VLM 不服从图内指令；毒性 0.0006 vs 0.99 |
| ch23-inspection-system.ipynb | 23 | 生产案例二：照片＋语音→记录→报告＋报告卡 | T4 免费 | 四字段一致，status=attention，报告卡结论换行不截断 |

## 无 notebook 的章（路线另有安排）

- ch01 多模态系统构成：无模型，纯骨架代码，已在本地跑通。
- ch16 视频生成与处理：视频生成走舰队网关（主轮已跑通 local-h3-n4900），不走 Colab；moviepy 处理管线为纯工程，已在本地跑通。
- ch17 巡检短视频装配：网关取片＋Kokoro 配音＋moviepy 装配；配音与装配已在本地跑通（7.0 秒成片），不再另备 notebook。
- ch18 多模态评估、ch22 数据管理、ch24 评估与交付：纯 CPU 脚本（评估汇总、数据工具、检查清单），已在本地跑通，无需 notebook。
- ch07/ch23 的服务骨架（配置、日志、接口、测试）与模型适配层：纯工程，已在本地跑通；模型腿的 Colab 版见上表对应 notebook。

## 纪律

- 本目录 notebook 只备制、不执行（执行在 Mac mini 的 Chrome 里开 Colab，由主线另行安排）。
- 本地除 LFM3-1.7B 外不跑任何模型；媒体生成只走网关；禁重下、钥内存、敏感清零。
- 主轮 16 章的旧路线结果一律标「旧路线结果，待 Colab 复核」，见 FACTS.md 补跑轮。
