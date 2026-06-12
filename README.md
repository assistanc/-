# 外贸销售智能工作台 MVP

本项目是一个本地部署的“外贸销售智能工作台”MVP，使用 Streamlit 构建 Web UI，使用本地 Ollama 接入 LLM 与 Embedding，使用 ChromaDB 做本地向量库，并集成翻译、网页采集和基础短视频生成能力。

## 1. 已完成功能

- 健康检查：检查 Ollama、ChromaDB、术语表。
- 知识问答：上传资料、写入 ChromaDB、基于本地知识库问答。
- 智能翻译：调用 Ollama 翻译文本/文件，并读取本地术语表保证专有名词一致。
- 网页采集：基于 requests + BeautifulSoup 采集静态网页，按 CSS 选择器抽取标题和正文，并保存 CSV/JSON。
- 短视频生成页：根据产品信息生成分镜脚本、SRT 字幕，并封装/执行 FFmpeg 图片合成视频命令。

## 2. 项目目录

```text
C:\Users\10077\Desktop\wor\销售
├── app.py                              # Streamlit Web 入口
├── requirements.txt                    # Python 依赖
├── configs
│   ├── settings.json                   # 模型、RAG、翻译、爬虫、视频配置
│   ├── glossary.csv                    # 本地术语表
│   └── crawler_rules.example.json      # 网页采集规则示例
├── scripts
│   └── init_project.py                 # 项目目录初始化脚本
├── src
│   ├── config.py                       # 配置加载
│   ├── rag/core.py                     # RAG 核心逻辑
│   ├── translate/core.py               # 翻译核心逻辑
│   ├── crawler/core.py                 # 网页采集核心逻辑
│   └── video/core.py                   # 短视频脚本、字幕、FFmpeg 合成逻辑
├── data                                # 上传文件、视频素材、ChromaDB 数据
└── outputs                             # 翻译、采集、视频导出结果
```

## 3. 安装前置软件

### 3.1 Python

要求 Python 3.10+。

```powershell
python --version
```

### 3.2 Ollama

安装 Ollama 后，启动服务：

```powershell
ollama serve
```

另开一个 PowerShell，拉取默认模型：

```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

检查模型：

```powershell
ollama list
```

如电脑配置较低，可在 `configs/settings.json` 中把 `qwen2.5:7b` 改成 `qwen2.5:3b` 或 `qwen2.5:1.5b`，并拉取对应模型。

### 3.3 FFmpeg

短视频合成功能需要本机安装 FFmpeg。

检查是否已安装：

```powershell
ffmpeg -version
```

如果提示找不到命令，请安装 FFmpeg 并把 `ffmpeg.exe` 加入系统 PATH。

Windows 常见方式：

```powershell
winget install Gyan.FFmpeg
```

安装后重新打开 PowerShell，再执行：

```powershell
ffmpeg -version
```

如果不想加入 PATH，也可以在 `configs/settings.json` 中配置：

```json
"video": {
  "ffmpeg_path": "C:\\ffmpeg\\bin\\ffmpeg.exe"
}
```

## 4. 安装 Python 依赖

进入项目目录：

```powershell
cd "C:\Users\10077\Desktop\wor\销售"
```

创建虚拟环境：

```powershell
python -m venv .venv
```

安装依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果下载慢，使用国内镜像：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 5
```

## 5. 启动 Web 服务

```powershell
cd "C:\Users\10077\Desktop\wor\销售"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8501
```

浏览器打开：

```text
http://127.0.0.1:8501
```

如果 8501 被占用，换端口：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8503
```

## 6. 演示操作步骤

### 6.1 健康检查

1. 左侧选择“健康检查”。
2. 点击“开始检查”。
3. 正常应看到 Ollama、ChromaDB、术语表均可用。

如果 Ollama 失败，确认：

```powershell
ollama serve
ollama list
```

### 6.2 知识问答

1. 左侧选择“知识问答”。
2. 进入“文档入库”页签。
3. 上传产品资料、FAQ、报价规则等文件。
4. 点击“保存并入库”。
5. 切换到“智能问答”页签。
6. 输入问题，例如：`这个产品适合哪些客户群体？`

支持文件：

```text
txt, md, csv, json, html, htm, docx, pdf
```

数据位置：

```text
data\uploads
data\chroma_db
```

### 6.3 智能翻译

1. 左侧选择“智能翻译”。
2. 选择“文本输入”或“文件上传”。
3. 选择目标语言。
4. 点击“开始翻译”。
5. 页面展示原文和译文对比，并支持下载 JSON/TXT。

术语表：

```text
configs\glossary.csv
```

术语表格式：

```csv
source,target,note
最小起订量,MOQ,外贸销售常用词
交期,lead time,外贸销售常用词
付款方式,payment terms,外贸销售常用词
```

导出位置：

```text
outputs\translations
```

### 6.4 网页采集

1. 左侧选择“网页采集”。
2. 输入完整 URL，例如 `https://example.com`。
3. 配置标题 CSS 选择器，默认 `h1`。
4. 配置正文 CSS 选择器，默认 `article, main, .content, .post-content, body`。
5. 点击“开始采集”。
6. 页面以 DataFrame 展示结果，并支持下载 CSV/JSON。

注意：当前爬虫只采集静态 HTML，不执行 JavaScript。

导出位置：

```text
outputs\crawler
```

### 6.5 短视频生成页

1. 左侧选择“短视频生成页”。
2. 在“产品信息”中输入产品名称、卖点、参数、适用客户、认证信息等。
3. 填写目标客户和补充卖点。
4. 选择视频时长。
5. 点击“生成视频脚本”。
6. 页面会展示：
   - 分镜脚本文本
   - 分镜结构表格
   - SRT 字幕预览
7. 上传图片素材，支持 `jpg、jpeg、png、webp、bmp`。
8. 点击“生成演示视频”。
9. 如果 FFmpeg 可用，系统会输出 MP4 并在页面中预览。

如果未安装 FFmpeg，页面会提示安装方式，并展示可复制的 FFmpeg 命令。

视频素材保存到：

```text
data\video_assets
```

脚本、字幕和视频输出到：

```text
outputs\videos
```

## 7. 关键配置

配置文件：

```text
configs\settings.json
```

主要字段：

```json
{
  "ollama": {
    "base_url": "http://localhost:11434",
    "llm_model": "qwen2.5:7b",
    "embedding_model": "nomic-embed-text",
    "request_timeout_seconds": 120,
    "embedding_timeout_seconds": 60
  },
  "rag": {
    "chroma_path": "data/chroma_db",
    "collection_name": "foreign_trade_knowledge",
    "data_dir": "data",
    "top_k": 4
  },
  "video": {
    "asset_dir": "data/video_assets",
    "output_dir": "outputs/videos",
    "default_duration_seconds": 20,
    "scene_duration_seconds": 4,
    "width": 1280,
    "height": 720,
    "fps": 25,
    "ffmpeg_path": "ffmpeg"
  }
}
```

## 8. 常见问题

### 8.1 Web 页面打不开

确认当前目录正确：

```powershell
cd "C:\Users\10077\Desktop\wor\销售"
Test-Path .\app.py
```

启动：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8501
```

### 8.2 Ollama 连接失败

```powershell
ollama serve
ollama list
```

确认 `configs/settings.json`：

```json
"base_url": "http://localhost:11434"
```

### 8.3 模型缺失

```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### 8.4 入库、问答、翻译或脚本生成超时

本地模型首次加载会比较慢。可以尝试：

- 等待模型加载完成后再试一次。
- 减少上传文档或输入文本长度。
- 使用更小的 LLM。
- 调大 `request_timeout_seconds`。

### 8.5 网页采集不到正文

尝试调整正文选择器：

```text
main
article
.content
.product-description
#content
body
```

如果网页由 JavaScript 渲染，当前静态爬虫无法完整采集。

### 8.6 视频合成失败

先检查 FFmpeg：

```powershell
ffmpeg -version
```

再检查图片格式是否为：

```text
jpg, jpeg, png, webp, bmp
```

如果 FFmpeg 的字幕滤镜不可用，需要安装带 libass/subtitles 支持的 FFmpeg 版本。

## 9. 清理数据

清空知识库：

```powershell
Remove-Item -Recurse -Force "C:\Users\10077\Desktop\wor\销售\data\chroma_db"
```

清空上传和输出：

```powershell
Remove-Item -Recurse -Force "C:\Users\10077\Desktop\wor\销售\data\uploads"
Remove-Item -Recurse -Force "C:\Users\10077\Desktop\wor\销售\data\translation_uploads"
Remove-Item -Recurse -Force "C:\Users\10077\Desktop\wor\销售\data\video_assets"
Remove-Item -Recurse -Force "C:\Users\10077\Desktop\wor\销售\outputs"
```

## 10. MVP 边界

当前版本聚焦 3 天内可演示的端到端主流程：

- 没有账号体系。
- 没有复杂权限控制。
- 没有多知识库管理。
- 网页采集不执行 JavaScript。
- 视频模块使用图片素材生成演示视频，不生成 AI 图片或真人口播音频。
- FFmpeg 合成依赖本机安装和本机编码能力。

## 11. 定时抓取网站并自动总结

新增入口：左侧导航选择“定时抓取总结”。

支持配置：

- 网站 URL：必须是完整 `http://` 或 `https://` 地址。
- 抓取频率：`每小时`、`每天`、`每周`，或 5 段 cron 表达式，例如 `0 9 * * 1`。
- 抓取内容范围：指定 CSS 选择器、整页正文、标题、列表、表格。
- 总结语言：默认中文。
- 总结长度：简短、详细、要点式。

数据保存：

```text
data/scheduled_crawler.sqlite3
```

每次执行会保存抓取时间、状态、网页标题、原始内容摘要、总结结果、错误信息和内容哈希。若网页内容与历史记录完全一致，会记录为 `duplicate`，不会重复生成总结。

启动定时任务：

```powershell
cd "C:\Users\10077\Desktop\wor\销售"
.\.venv\Scripts\python.exe scripts\run_scheduled_scraper.py
```

只执行一次到期任务：

```powershell
.\.venv\Scripts\python.exe scripts\run_scheduled_scraper.py --once
```

相关环境变量：

```text
OPENAI_API_KEY=sk-...              # 配置后优先使用 OpenAI Responses API 总结
OPENAI_MODEL=gpt-5.4-mini          # 可选，不配置则使用 configs/settings.json
SCRAPER_TIMEOUT_MS=20000           # 可选，网页请求超时毫秒数
SCRAPER_USER_AGENT=YourBot/1.0     # 可选，网页请求 User-Agent
```

如果未配置 `OPENAI_API_KEY`，系统会回退到 `configs/settings.json` 中的本地 Ollama 模型。

安全边界：

- 默认遵守目标站点 `robots.txt`。
- 默认最小抓取间隔为 15 分钟，可在 `scheduled_crawler.min_interval_seconds` 调整。
- 不实现验证码、登录限制、反爬绕过。
- 当前只支持普通公开静态网页；需要复杂动态渲染的网站可后续在抓取器接口中接入 Playwright。
