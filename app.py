"""
外贸销售智能工作台 MVP Web 入口。

当前功能：
    - 健康检查：检查 Ollama 与 ChromaDB。
    - 知识问答：上传资料、入库 ChromaDB，并基于 RAG 问答。
    - 智能翻译：调用本地 Ollama 翻译文本/文件，并使用本地术语表保证专有名词一致。
    - 网页采集：基于 requests + BeautifulSoup 采集静态网页，并保存 CSV/JSON。

职责边界：
    - 本文件只负责 Streamlit 页面展示、用户输入、加载状态、异常提示和下载交互。
    - 核心业务逻辑放在 src/rag/core.py、src/translate/core.py、src/crawler/core.py。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import ConfigError, load_settings, resolve_project_path
from src.crawler.core import (
    CrawlParseError,
    CrawlRequestError,
    CrawlRule,
    CrawlerError,
    InvalidUrlError,
    crawl_page,
    results_to_records,
)
from src.crawler.scheduled import (
    ScheduleValidationError,
    ScheduledCrawlerError,
    ScheduledSite,
    delete_site,
    init_storage,
    list_runs,
    list_sites,
    run_site_now,
    save_site,
)
from src.rag.core import (
    ChromaDBError,
    DocumentIngestError,
    KnowledgeBaseEmptyError,
    OllamaConnectionError,
    OllamaModelError,
    OllamaTimeoutError,
    RagError,
    check_chroma_health,
    check_ollama_health,
    ingest_documents,
    query_knowledge_base,
)
from src.translate.core import (
    GlossaryError,
    TranslationError,
    TranslationFileError,
    TranslationModelError,
    TranslationTimeoutError,
    load_glossary,
    translate_file,
    translate_text,
)
from src.video.core import (
    FFmpegError,
    VideoAssetError,
    VideoError,
    VideoModelError,
    VideoTimeoutError,
    create_video,
    generate_script,
    generate_srt,
)


RAG_UPLOAD_DIR_NAME = "uploads"
TRANSLATION_UPLOAD_DIR_NAME = "translation_uploads"
VIDEO_ASSET_UPLOAD_DIR_NAME = "video_assets"
SUPPORTED_KB_UPLOAD_TYPES = ["txt", "md", "csv", "json", "html", "htm", "docx", "pdf"]
SUPPORTED_TRANSLATION_TYPES = ["txt", "md", "csv", "json", "html", "htm", "docx", "pdf"]
SUPPORTED_VIDEO_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
TARGET_LANGUAGES = ["English", "中文", "Spanish", "French", "German", "Arabic", "Russian", "Japanese", "Korean"]
PAGES = ["健康检查", "知识问答", "智能翻译", "网页采集", "定时抓取总结", "短视频生成页"]
CONTENT_SCOPE_OPTIONS = {
    "指定 CSS 选择器": "selector",
    "整页正文": "page_text",
    "标题": "title",
    "列表": "lists",
    "表格": "tables",
}
SUMMARY_LENGTHS = ["简短", "详细", "要点式"]


def main() -> None:
    """Streamlit 应用入口。"""
    settings = _load_settings_for_ui()
    if not settings:
        return

    ui_cfg = settings.get("ui", {})
    st.set_page_config(
        page_title=ui_cfg.get("page_title", "外贸销售智能工作台"),
        page_icon=ui_cfg.get("page_icon", "FT"),
        layout="wide",
    )

    _init_session_state()
    _render_sidebar(settings)

    selected_page = st.session_state.get("selected_page", "健康检查")
    if selected_page == "健康检查":
        render_health_page(settings)
    elif selected_page == "知识问答":
        render_knowledge_page(settings)
    elif selected_page == "智能翻译":
        render_translation_page(settings)
    elif selected_page == "网页采集":
        render_crawler_page(settings)
    elif selected_page == "定时抓取总结":
        render_scheduled_crawler_page(settings)
    elif selected_page == "短视频生成页":
        render_video_page(settings)
    else:
        st.warning("未知页面，请从左侧导航重新选择。")


def _load_settings_for_ui() -> dict[str, Any] | None:
    """加载配置并在页面上展示初始化错误。"""
    try:
        return load_settings()
    except ConfigError as exc:
        st.set_page_config(page_title="外贸销售智能工作台", layout="wide")
        st.error(f"配置加载失败：{exc}")
        st.stop()
    except Exception as exc:
        st.set_page_config(page_title="外贸销售智能工作台", layout="wide")
        st.error(f"系统初始化失败：{exc}")
        st.stop()
    return None


def _init_session_state() -> None:
    """初始化 Streamlit 会话状态。"""
    st.session_state.setdefault("selected_page", "健康检查")
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("last_translation_result", None)
    st.session_state.setdefault("last_crawl_results", [])
    st.session_state.setdefault("last_video_script", None)
    st.session_state.setdefault("last_video_create_result", None)


def _render_sidebar(settings: dict[str, Any]) -> None:
    """渲染侧边栏导航和关键配置。"""
    with st.sidebar:
        st.title(settings.get("app_name", "外贸销售智能工作台 MVP"))
        st.caption("本地部署 · Ollama · ChromaDB")

        st.radio(
            "功能导航",
            PAGES,
            key="selected_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("当前配置")
        st.text(f"LLM：{settings['ollama']['llm_model']}")
        st.text(f"Embedding：{settings['ollama']['embedding_model']}")
        st.text(f"向量库：{settings['rag']['collection_name']}")
        st.text(f"术语表：{settings.get('translate', {}).get('glossary_path', '未配置')}")
        st.text(f"定时抓取库：{settings.get('scheduled_crawler', {}).get('db_path', 'data/scheduled_crawler.sqlite3')}")
        st.text(f"视频输出：{settings.get('video', {}).get('output_dir', 'outputs/videos')}")


def render_health_page(settings: dict[str, Any]) -> None:
    """健康检查页：展示 Ollama 与 ChromaDB 状态。"""
    st.header("健康检查")
    st.caption("确认本地模型服务、向量数据库和术语表配置是否满足 MVP 演示条件。")

    if st.button("开始检查", type="primary"):
        with st.spinner("正在检查 Ollama、ChromaDB 和术语表，请稍候..."):
            ollama_status = check_ollama_health(settings)
            chroma_status = check_chroma_health(settings)
            glossary_status = _check_glossary_status(settings)
        st.session_state["last_ollama_status"] = ollama_status
        st.session_state["last_chroma_status"] = chroma_status
        st.session_state["last_glossary_status"] = glossary_status

    ollama_status = st.session_state.get("last_ollama_status")
    chroma_status = st.session_state.get("last_chroma_status")
    glossary_status = st.session_state.get("last_glossary_status")

    col1, col2, col3 = st.columns(3)
    with col1:
        _render_status_card(
            title="Ollama",
            status=ollama_status,
            details={
                "服务地址": settings["ollama"]["base_url"],
                "大模型": settings["ollama"]["llm_model"],
                "Embedding 模型": settings["ollama"]["embedding_model"],
            },
        )

    with col2:
        _render_status_card(
            title="ChromaDB",
            status=chroma_status,
            details={
                "持久化路径": str(resolve_project_path(settings["rag"]["chroma_path"])),
                "集合名称": settings["rag"]["collection_name"],
            },
        )

    with col3:
        _render_status_card(
            title="术语表",
            status=glossary_status,
            details={
                "路径": str(resolve_project_path(settings.get("translate", {}).get("glossary_path", "configs/glossary.csv"))),
            },
        )

    with st.expander("本地启动提示", expanded=False):
        st.code(
            "ollama serve\n"
            "ollama pull qwen2.5:7b\n"
            "ollama pull nomic-embed-text\n"
            ".\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.port=8501",
            language="powershell",
        )


def render_knowledge_page(settings: dict[str, Any]) -> None:
    """知识问答页：上传资料、触发入库、聊天问答。"""
    st.header("知识问答")
    st.caption("上传外贸产品资料、FAQ、报价规则或客户沟通素材后，可基于本地知识库问答。")

    upload_tab, chat_tab = st.tabs(["文档入库", "智能问答"])

    with upload_tab:
        _render_upload_panel(settings)

    with chat_tab:
        _render_chat_panel(settings)


def render_translation_page(settings: dict[str, Any]) -> None:
    """智能翻译页：文本/文件翻译、术语表一致性和导出。"""
    st.header("智能翻译")
    st.caption("调用本地 Ollama 翻译文本或文件，并读取本地术语表保证产品专有名词一致。")

    translate_cfg = settings.get("translate", {})
    glossary_path = resolve_project_path(translate_cfg.get("glossary_path", "configs/glossary.csv"))

    with st.expander("当前术语表", expanded=False):
        st.write(f"术语表路径：`{glossary_path}`")
        try:
            terms = load_glossary(settings)
            if terms:
                st.dataframe(
                    [{"source": term.source, "target": term.target, "note": term.note} for term in terms],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("术语表为空。")
        except GlossaryError as exc:
            st.warning(f"术语表不可用：{exc}")

    mode = st.radio("输入方式", ["文本输入", "文件上传"], horizontal=True)
    target_language = st.selectbox(
        "目标语言",
        TARGET_LANGUAGES,
        index=_default_language_index(settings),
    )

    input_text = ""
    uploaded_file = None
    saved_file_path: Path | None = None

    if mode == "文本输入":
        input_text = st.text_area(
            "待翻译文本",
            height=240,
            placeholder="请输入产品资料、询盘回复、报价说明或客户邮件内容...",
        )
    else:
        uploaded_file = st.file_uploader("上传待翻译文件", type=SUPPORTED_TRANSLATION_TYPES)

    translate_clicked = st.button("开始翻译", type="primary")
    if translate_clicked:
        try:
            with st.spinner("正在准备待翻译内容..."):
                if mode == "文本输入":
                    if not input_text.strip():
                        raise TranslationError("请输入待翻译文本。")
                    source_name = "文本输入"
                else:
                    if uploaded_file is None:
                        raise TranslationFileError("请先上传待翻译文件。")
                    saved_file_path = _save_uploaded_file(settings, uploaded_file, TRANSLATION_UPLOAD_DIR_NAME)
                    source_name = uploaded_file.name

            with st.spinner("正在调用本地 Ollama 翻译，并校验术语表一致性..."):
                if mode == "文本输入":
                    result = translate_text(
                        settings=settings,
                        text=input_text,
                        target_language=target_language,
                        source_name=source_name,
                        save_result=True,
                    )
                else:
                    result = translate_file(
                        settings=settings,
                        file_path=saved_file_path,
                        target_language=target_language,
                        save_result=True,
                    )

            st.session_state["last_translation_result"] = result
            st.success("翻译完成。")

        except (GlossaryError, TranslationFileError, TranslationTimeoutError, TranslationModelError, TranslationError) as exc:
            st.error(f"翻译失败：{exc}")
        except Exception as exc:
            st.error(f"翻译过程中出现未预期错误：{exc}")

    result = st.session_state.get("last_translation_result")
    if result:
        _render_translation_result(result)


def render_crawler_page(settings: dict[str, Any]) -> None:
    """网页采集页：输入 URL 和 CSS 规则，展示 DataFrame 结果。"""
    st.header("网页采集")
    st.caption("基于 requests + BeautifulSoup 采集静态网页。适合采集产品页、文章页、竞品介绍页等可直接返回 HTML 的页面。")

    url = st.text_input("网页 URL", placeholder="https://example.com/product-page")

    col1, col2 = st.columns(2)
    with col1:
        title_selector = st.text_input("标题 CSS 选择器", value="h1")
    with col2:
        content_selector = st.text_input("正文 CSS 选择器", value="article, main, .content, .post-content, body")

    col3, col4 = st.columns(2)
    with col3:
        remove_selectors = st.text_input("移除噪声选择器", value="script, style, nav, footer, header, aside")
    with col4:
        encoding = st.text_input("网页编码（可选）", value="", placeholder="例如 utf-8 或 gbk")

    if st.button("开始采集", type="primary"):
        rule = CrawlRule(
            title_selector=title_selector,
            content_selector=content_selector,
            remove_selectors=remove_selectors,
            encoding=encoding,
        )
        try:
            with st.spinner("正在请求网页、解析 HTML 并保存 CSV/JSON..."):
                result = crawl_page(settings=settings, url=url, rule=rule, save_result=True)
            st.session_state["last_crawl_results"] = [result]
            st.success("采集完成。")
        except (InvalidUrlError, CrawlRequestError, CrawlParseError, CrawlerError) as exc:
            st.error(f"采集失败：{exc}")
        except Exception as exc:
            st.error(f"采集过程中出现未预期错误：{exc}")

    results = st.session_state.get("last_crawl_results", [])
    if results:
        _render_crawl_results(results)

    with st.expander("规则配置示例", expanded=False):
        st.code(
            json.dumps(
                {
                    "title_selector": "h1",
                    "content_selector": "article, main, .content, .post-content, body",
                    "remove_selectors": "script, style, nav, footer, header, aside",
                    "encoding": "",
                },
                ensure_ascii=False,
                indent=2,
            ),
            language="json",
        )


def render_scheduled_crawler_page(settings: dict[str, Any]) -> None:
    """定时抓取总结页：管理网站配置、手动执行和查看历史记录。"""
    st.header("定时抓取总结")
    st.caption("配置公开网页后，由后台脚本按频率抓取、清洗正文并调用 OpenAI 或本地 Ollama 自动总结。")

    try:
        db_path = init_storage(settings)
    except Exception as exc:
        st.error(f"初始化定时抓取存储失败：{exc}")
        return

    task_tab, history_tab, run_tab = st.tabs(["任务管理", "历史记录", "启动说明"])

    with task_tab:
        st.caption(f"配置数据库：{db_path}")
        sites = list_sites(settings)
        if sites:
            st.dataframe(_scheduled_site_records(sites), use_container_width=True, hide_index=True)
        else:
            st.info("还没有定时抓取任务。")

        with st.expander("新增抓取任务", expanded=not sites):
            _render_scheduled_site_form(settings, None)

        if sites:
            selected_site = _select_site("选择要管理的任务", sites, key="scheduled_manage_site")
            if selected_site:
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("立即抓取", type="primary", key=f"run_site_{selected_site.id}"):
                        try:
                            with st.spinner("正在抓取网页并生成总结..."):
                                run = run_site_now(settings, selected_site.id or 0)
                            st.session_state["last_scheduled_run"] = run
                            if run.status == "success":
                                st.success("抓取并总结完成。")
                            elif run.status == "duplicate":
                                st.info("内容与历史记录相同，已跳过重复总结。")
                            else:
                                st.error(f"抓取失败：{run.error_message}")
                        except ScheduledCrawlerError as exc:
                            st.error(f"任务执行失败：{exc}")
                        except Exception as exc:
                            st.error(f"任务执行出现未预期错误：{exc}")
                with col2:
                    confirm_delete = st.checkbox("确认删除该任务及历史记录", key=f"confirm_delete_{selected_site.id}")
                    if st.button("删除任务", disabled=not confirm_delete, key=f"delete_site_{selected_site.id}"):
                        delete_site(settings, selected_site.id or 0)
                        st.success("任务已删除。")
                        st.rerun()

                with st.expander("编辑选中任务", expanded=False):
                    _render_scheduled_site_form(settings, selected_site)

        last_run = st.session_state.get("last_scheduled_run")
        if last_run:
            st.subheader("最近一次手动抓取")
            _render_scheduled_run_detail(last_run)

    with history_tab:
        sites = list_sites(settings)
        selected_site = _select_site("按任务筛选", sites, key="scheduled_history_site", include_all=True)
        site_id = None if selected_site is None else selected_site.id
        runs = list_runs(settings, site_id=site_id, limit=100)
        if runs:
            st.dataframe(_scheduled_run_records(runs), use_container_width=True, hide_index=True)
            run_options = {f"{run.id} - {run.status} - {run.started_at}": run for run in runs}
            selected_label = st.selectbox("查看记录详情", list(run_options.keys()))
            _render_scheduled_run_detail(run_options[selected_label])
        else:
            st.info("暂无抓取历史。")

    with run_tab:
        st.write("定时任务需要在 Streamlit 之外启动一个后台脚本。普通公开静态网页使用 requests 抓取；需要登录或复杂动态渲染的网站暂不支持，后续可在预留的抓取器接口中接入 Playwright。")
        st.code(
            'cd "C:\\Users\\10077\\Desktop\\wor\\销售"\n'
            ".\\.venv\\Scripts\\python.exe scripts\\run_scheduled_scraper.py",
            language="powershell",
        )
        st.write("只执行一次到期任务可使用：")
        st.code(
            'cd "C:\\Users\\10077\\Desktop\\wor\\销售"\n'
            ".\\.venv\\Scripts\\python.exe scripts\\run_scheduled_scraper.py --once",
            language="powershell",
        )
        st.write("相关环境变量：")
        st.code(
            "OPENAI_API_KEY=sk-...\n"
            "OPENAI_MODEL=gpt-5.4-mini\n"
            "SCRAPER_TIMEOUT_MS=20000\n"
            "SCRAPER_USER_AGENT=ForeignTradeSalesBot/1.0",
            language="text",
        )


def render_video_page(settings: dict[str, Any]) -> None:
    """短视频生成页：生成分镜脚本、字幕预览并调用 FFmpeg 合成演示视频。"""
    st.header("短视频生成页")
    st.caption("根据产品资料调用本地 Ollama 生成短视频分镜脚本，再用图片素材和 SRT 字幕合成演示视频。")

    video_cfg = settings.get("video", {})
    default_duration = int(video_cfg.get("default_duration_seconds", 20))

    product_info = st.text_area(
        "产品信息",
        height=180,
        placeholder="请输入产品名称、核心卖点、参数、适用客户、使用场景、认证信息等...",
    )

    col1, col2 = st.columns(2)
    with col1:
        target_audience = st.text_input("目标客户", value="外贸采购商、批发商、品牌方或跨境电商买家")
    with col2:
        duration_seconds = st.slider("视频时长（秒）", min_value=12, max_value=60, value=default_duration, step=4)

    selling_points = st.text_area(
        "补充卖点（可选）",
        height=100,
        placeholder="例如：支持 OEM/ODM、交期稳定、通过 CE 认证、适合欧美市场...",
    )

    if st.button("生成视频脚本", type="primary"):
        try:
            with st.spinner("正在调用本地 Ollama 生成短视频分镜脚本..."):
                script_result = generate_script(
                    settings=settings,
                    product_info=product_info,
                    target_audience=target_audience,
                    selling_points=selling_points,
                    duration_seconds=duration_seconds,
                    save_result=True,
                )
            st.session_state["last_video_script"] = script_result
            st.session_state["last_video_create_result"] = None
            st.success("视频脚本生成完成。")
        except (VideoTimeoutError, VideoModelError, VideoError) as exc:
            st.error(f"脚本生成失败：{exc}")
        except Exception as exc:
            st.error(f"脚本生成过程中出现未预期错误：{exc}")

    script_result = st.session_state.get("last_video_script")
    if script_result:
        _render_video_script_result(script_result)
        _render_video_create_panel(settings, script_result)


def _render_upload_panel(settings: dict[str, Any]) -> None:
    """渲染知识库文件上传和入库按钮。"""
    st.subheader("上传资料")
    st.write("支持 txt、md、csv、json、html、docx、pdf。上传后会保存到 data/uploads 并写入 ChromaDB。")

    uploaded_files = st.file_uploader(
        "选择一个或多个知识库文件",
        type=SUPPORTED_KB_UPLOAD_TYPES,
        accept_multiple_files=True,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        ingest_clicked = st.button("保存并入库", type="primary", disabled=not uploaded_files)
    with col2:
        st.info("首次入库需要等待本地 Embedding 模型加载，耗时取决于机器性能和文档大小。")

    if not ingest_clicked:
        return

    try:
        with st.spinner("正在保存上传文件..."):
            saved_files = [_save_uploaded_file(settings, file, RAG_UPLOAD_DIR_NAME) for file in uploaded_files]

        with st.spinner("正在切分文档、调用 Ollama Embedding 并写入 ChromaDB..."):
            result = ingest_documents(settings)

        st.success(
            f"入库完成：本次保存 {len(saved_files)} 个文件，"
            f"处理 {result.file_count} 个文件，写入/更新 {result.chunk_count} 个文本切片，"
            f"当前集合总量 {result.collection_count}。"
        )

        if result.skipped_files:
            with st.expander("被跳过的文件", expanded=True):
                for skipped in result.skipped_files:
                    st.warning(skipped)

    except (DocumentIngestError, ChromaDBError, OllamaConnectionError, OllamaTimeoutError, OllamaModelError) as exc:
        st.error(f"入库失败：{exc}")
    except Exception as exc:
        st.error(f"入库过程中出现未预期错误：{exc}")


def _render_chat_panel(settings: dict[str, Any]) -> None:
    """渲染知识库聊天问答界面。"""
    st.subheader("知识库问答")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("清空对话"):
            st.session_state["chat_messages"] = []
            st.rerun()
    with col2:
        st.caption("回答会优先基于 ChromaDB 检索结果，并在末尾给出引用来源。")

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("请输入你的外贸销售问题，例如：这个产品适合哪些客户群体？")
    if not user_question:
        return

    st.session_state["chat_messages"].append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("正在检索知识库并调用本地大模型生成回答..."):
                result = query_knowledge_base(settings, user_question)

            st.markdown(result.answer)
            _render_retrieved_contexts(result.contexts)
            st.session_state["chat_messages"].append({"role": "assistant", "content": result.answer})

        except KnowledgeBaseEmptyError as exc:
            message = f"知识库暂不可用：{exc}"
            st.warning(message)
            st.session_state["chat_messages"].append({"role": "assistant", "content": message})
        except (ChromaDBError, OllamaConnectionError, OllamaTimeoutError, OllamaModelError, RagError) as exc:
            message = f"问答失败：{exc}"
            st.error(message)
            st.session_state["chat_messages"].append({"role": "assistant", "content": message})
        except Exception as exc:
            message = f"问答过程中出现未预期错误：{exc}"
            st.error(message)
            st.session_state["chat_messages"].append({"role": "assistant", "content": message})


def _render_translation_result(result: Any) -> None:
    """展示翻译对比结果和导出按钮。"""
    st.subheader("翻译结果")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**原文**")
        st.text_area("原文内容", value=result.original_text, height=320, label_visibility="collapsed")

    with col2:
        st.markdown(f"**译文（{result.target_language}）**")
        st.text_area("译文内容", value=result.translated_text, height=320, label_visibility="collapsed")

    if result.glossary_terms:
        st.markdown("**命中的术语表**")
        st.dataframe(
            [
                {
                    "原术语": term.source,
                    "固定译法": term.expected_text,
                    "备注": term.note,
                }
                for term in result.glossary_terms
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("本次文本未命中术语表。")

    download_payload = {
        "source_name": result.source_name,
        "target_language": result.target_language,
        "original_text": result.original_text,
        "translated_text": result.translated_text,
        "glossary_terms": [
            {
                "source": term.source,
                "target": term.target,
                "expected_text": term.expected_text,
                "note": term.note,
            }
            for term in result.glossary_terms
        ],
        "output_json_path": result.output_json_path,
        "output_txt_path": result.output_txt_path,
    }

    col3, col4 = st.columns(2)
    with col3:
        st.download_button(
            "下载 JSON",
            data=json.dumps(download_payload, ensure_ascii=False, indent=2),
            file_name="translation_result.json",
            mime="application/json",
        )
    with col4:
        st.download_button(
            "下载 TXT",
            data=f"【原文】\n{result.original_text}\n\n【译文】\n{result.translated_text}\n",
            file_name="translation_result.txt",
            mime="text/plain",
        )

    if result.output_json_path or result.output_txt_path:
        st.caption(f"本地导出：{result.output_json_path or ''} {result.output_txt_path or ''}")


def _render_crawl_results(results: list[Any]) -> None:
    """展示网页采集结果和下载入口。"""
    st.subheader("采集结果")
    records = results_to_records(results)
    st.dataframe(records, use_container_width=True, hide_index=True)

    first_result = results[0]
    if first_result.content:
        with st.expander("查看正文", expanded=False):
            st.markdown(f"**{first_result.title}**")
            st.write(first_result.content)

    json_payload = json.dumps([result.__dict__ for result in results], ensure_ascii=False, indent=2)
    csv_payload = _crawl_results_to_csv_text(results)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "下载 JSON",
            data=json_payload,
            file_name="crawl_results.json",
            mime="application/json",
        )
    with col2:
        st.download_button(
            "下载 CSV",
            data=csv_payload,
            file_name="crawl_results.csv",
            mime="text/csv",
        )

    if first_result.output_json_path or first_result.output_csv_path:
        st.caption(f"本地导出：{first_result.output_json_path or ''} {first_result.output_csv_path or ''}")


def _render_video_script_result(script_result: Any) -> None:
    """展示视频脚本、分镜表格和 SRT 字幕预览。"""
    st.subheader("生成脚本")
    st.text_area("脚本文本", value=script_result.script_text, height=320, label_visibility="collapsed")

    st.markdown("**分镜结构**")
    st.dataframe(
        [
            {
                "镜头": scene.scene_id,
                "时长": scene.duration_seconds,
                "画面建议": scene.visual,
                "字幕": scene.subtitle,
                "旁白": scene.voiceover,
            }
            for scene in script_result.scenes
        ],
        use_container_width=True,
        hide_index=True,
    )

    srt_text = generate_srt(script_result.scenes)
    with st.expander("字幕预览（SRT）", expanded=True):
        st.code(srt_text, language="srt")

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "下载脚本 JSON",
            data=json.dumps(
                {
                    "title": script_result.title,
                    "script_text": script_result.script_text,
                    "scenes": [scene.__dict__ for scene in script_result.scenes],
                    "output_json_path": script_result.output_json_path,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file_name="video_script.json",
            mime="application/json",
        )
    with col2:
        st.download_button(
            "下载字幕 SRT",
            data=srt_text,
            file_name="video_subtitles.srt",
            mime="text/plain",
        )

    if script_result.output_json_path:
        st.caption(f"脚本本地导出：{script_result.output_json_path}")


def _render_video_create_panel(settings: dict[str, Any], script_result: Any) -> None:
    """渲染视频合成面板。"""
    st.subheader("生成演示视频")
    st.write("上传图片素材后，系统会为每个镜头循环匹配图片，并调用本地 FFmpeg 合成带字幕的 MP4。")

    uploaded_images = st.file_uploader(
        "上传图片素材",
        type=SUPPORTED_VIDEO_IMAGE_TYPES,
        accept_multiple_files=True,
        help="建议上传与分镜数量接近的产品图、场景图或卖点图。",
    )

    col1, col2 = st.columns(2)
    with col1:
        output_filename = st.text_input("输出视频文件名", value="foreign_trade_demo.mp4")
    with col2:
        dry_run = st.checkbox("只生成 FFmpeg 命令，不执行", value=False)

    if st.button("生成演示视频", type="primary"):
        try:
            with st.spinner("正在保存图片素材..."):
                image_paths = [
                    _save_uploaded_file(settings, uploaded_image, VIDEO_ASSET_UPLOAD_DIR_NAME)
                    for uploaded_image in (uploaded_images or [])
                ]

            with st.spinner("正在生成 SRT 字幕并调用 FFmpeg 合成视频..."):
                create_result = create_video(
                    settings=settings,
                    script=script_result,
                    image_paths=image_paths,
                    output_filename=output_filename,
                    execute=not dry_run,
                )

            st.session_state["last_video_create_result"] = create_result
            if create_result.executed:
                st.success("演示视频生成完成。")
            else:
                st.info("已生成字幕和 FFmpeg 命令，未执行视频合成。")

        except (VideoAssetError, FFmpegError, VideoError) as exc:
            st.error(f"视频合成失败：{exc}")
        except Exception as exc:
            st.error(f"视频合成过程中出现未预期错误：{exc}")

    create_result = st.session_state.get("last_video_create_result")
    if create_result:
        st.markdown("**FFmpeg 命令**")
        st.code(create_result.command_text, language="powershell")
        st.caption(f"SRT 字幕：{create_result.srt_path}")
        st.caption(f"视频输出：{create_result.output_video_path}")

        output_path = Path(create_result.output_video_path)
        if create_result.executed and output_path.exists():
            st.video(str(output_path))
            st.download_button(
                "下载 MP4",
                data=output_path.read_bytes(),
                file_name=output_path.name,
                mime="video/mp4",
            )


def _render_scheduled_site_form(settings: dict[str, Any], site: ScheduledSite | None) -> None:
    """渲染新增或编辑定时抓取任务表单。"""
    prefix = f"site_{site.id}" if site and site.id else "site_new"
    default_scope_label = _scope_value_to_label(site.content_scope if site else "selector")
    default_frequency_label = "cron 表达式" if site and site.frequency not in {"每小时", "每天", "每周"} else (site.frequency if site else "每小时")

    with st.form(f"{prefix}_form"):
        name = st.text_input("任务名称", value=site.name if site else "竞品/行业网页监控")
        url = st.text_input("网站 URL", value=site.url if site else "", placeholder="https://example.com/news")
        enabled = st.checkbox("启用定时抓取", value=site.enabled if site else True)

        col1, col2 = st.columns(2)
        with col1:
            frequency_label = st.selectbox(
                "抓取频率",
                ["每小时", "每天", "每周", "cron 表达式"],
                index=["每小时", "每天", "每周", "cron 表达式"].index(default_frequency_label),
            )
        with col2:
            cron_expression = st.text_input(
                "cron 表达式",
                value=site.frequency if site and default_frequency_label == "cron 表达式" else "0 * * * *",
                disabled=frequency_label != "cron 表达式",
                help="5 段 cron：分钟 小时 日 月 星期，例如 0 9 * * 1 表示每周一 09:00。",
            )

        col3, col4 = st.columns(2)
        with col3:
            scope_label = st.selectbox(
                "抓取内容范围",
                list(CONTENT_SCOPE_OPTIONS.keys()),
                index=list(CONTENT_SCOPE_OPTIONS.keys()).index(default_scope_label),
            )
        with col4:
            summary_length = st.selectbox(
                "总结长度",
                SUMMARY_LENGTHS,
                index=SUMMARY_LENGTHS.index(site.summary_length) if site and site.summary_length in SUMMARY_LENGTHS else 0,
            )

        summary_language = st.text_input("总结语言", value=site.summary_language if site else "中文")

        col5, col6 = st.columns(2)
        with col5:
            title_selector = st.text_input("标题 CSS 选择器", value=site.title_selector if site else "h1")
        with col6:
            content_selector = st.text_input(
                "正文 CSS 选择器",
                value=site.content_selector if site else "article, main, .content, .post-content, body",
                disabled=CONTENT_SCOPE_OPTIONS[scope_label] not in {"selector"},
            )

        col7, col8 = st.columns(2)
        with col7:
            remove_selectors = st.text_input(
                "移除噪声选择器",
                value=site.remove_selectors if site else "script, style, nav, footer, header, aside",
            )
        with col8:
            encoding = st.text_input("网页编码（可选）", value=site.encoding if site else "", placeholder="例如 utf-8 或 gbk")

        submitted = st.form_submit_button("保存任务", type="primary")

    if not submitted:
        return

    frequency = cron_expression.strip() if frequency_label == "cron 表达式" else frequency_label
    payload = ScheduledSite(
        id=site.id if site else None,
        name=name,
        url=url,
        frequency=frequency,
        content_scope=CONTENT_SCOPE_OPTIONS[scope_label],
        title_selector=title_selector,
        content_selector=content_selector,
        remove_selectors=remove_selectors,
        encoding=encoding,
        summary_language=summary_language,
        summary_length=summary_length,
        enabled=enabled,
        created_at=site.created_at if site else "",
        updated_at=site.updated_at if site else "",
        last_run_at=site.last_run_at if site else None,
        next_run_at=None,
    )

    try:
        save_site(settings, payload)
        st.success("任务已保存。")
        st.rerun()
    except ScheduleValidationError as exc:
        st.error(f"任务配置不合法：{exc}")
    except ScheduledCrawlerError as exc:
        st.error(f"保存任务失败：{exc}")
    except Exception as exc:
        st.error(f"保存任务出现未预期错误：{exc}")


def _select_site(
    label: str,
    sites: list[ScheduledSite],
    key: str,
    include_all: bool = False,
) -> ScheduledSite | None:
    """渲染任务选择器。"""
    options: dict[str, ScheduledSite | None] = {}
    if include_all:
        options["全部任务"] = None
    for site in sites:
        status = "启用" if site.enabled else "停用"
        options[f"{site.id} - {site.name}（{status}）"] = site
    if not options:
        return None
    selected_label = st.selectbox(label, list(options.keys()), key=key)
    return options[selected_label]


def _scheduled_site_records(sites: list[ScheduledSite]) -> list[dict[str, Any]]:
    """任务列表 DataFrame 记录。"""
    return [
        {
            "ID": site.id,
            "任务": site.name,
            "URL": site.url,
            "频率": site.frequency,
            "范围": _scope_value_to_label(site.content_scope),
            "语言": site.summary_language,
            "长度": site.summary_length,
            "启用": "是" if site.enabled else "否",
            "上次抓取": site.last_run_at or "",
            "下次抓取": site.next_run_at or "",
        }
        for site in sites
    ]


def _scheduled_run_records(runs: list[Any]) -> list[dict[str, Any]]:
    """历史记录 DataFrame 记录。"""
    return [
        {
            "ID": run.id,
            "任务ID": run.site_id,
            "开始时间": run.started_at,
            "状态": run.status,
            "标题": run.title,
            "摘要预览": run.summary[:160] + ("..." if len(run.summary) > 160 else ""),
            "失败原因": run.error_message,
        }
        for run in runs
    ]


def _render_scheduled_run_detail(run: Any) -> None:
    """展示一次定时抓取记录详情。"""
    st.markdown(f"**状态：{run.status}**")
    st.caption(f"开始：{run.started_at}；结束：{run.finished_at or ''}；URL：{run.url}")
    if run.title:
        st.markdown(f"**标题：{run.title}**")
    if run.error_message:
        st.error(run.error_message)
    if run.summary:
        st.markdown("**总结结果**")
        st.write(run.summary)
    if run.raw_excerpt:
        with st.expander("原始内容摘要", expanded=False):
            st.write(run.raw_excerpt)
    if run.duplicate_of_run_id:
        st.caption(f"重复内容来源记录 ID：{run.duplicate_of_run_id}")


def _scope_value_to_label(value: str) -> str:
    for label, scope_value in CONTENT_SCOPE_OPTIONS.items():
        if scope_value == value:
            return label
    return "指定 CSS 选择器"


def _save_uploaded_file(settings: dict[str, Any], uploaded_file: Any, sub_dir_name: str) -> Path:
    """保存 Streamlit 上传文件到 data 下的指定子目录。"""
    data_dir = resolve_project_path(settings["rag"]["data_dir"])
    upload_dir = data_dir / sub_dir_name
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _safe_filename(uploaded_file.name)
    target_path = upload_dir / safe_name
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def _safe_filename(filename: str) -> str:
    """生成安全文件名，避免上传文件名包含路径分隔符。"""
    name = Path(filename).name.strip()
    if not name:
        return "uploaded_document.txt"
    return name.replace("/", "_").replace("\\", "_")


def _render_status_card(title: str, status: dict[str, Any] | None, details: dict[str, str]) -> None:
    """渲染健康检查状态块。"""
    st.subheader(title)

    if status is None:
        st.info("尚未检查。")
    elif status.get("ok"):
        st.success(status.get("message", "连接正常。"))
    else:
        st.error(status.get("message", "连接异常。"))

    for label, value in details.items():
        st.text(f"{label}：{value}")

    if status and "count" in status:
        st.metric("数量", status.get("count", 0))
    if status and status.get("models"):
        with st.expander("已安装 Ollama 模型", expanded=False):
            for model in status["models"]:
                st.code(model)


def _render_retrieved_contexts(contexts: list[Any]) -> None:
    """展示本次检索命中的上下文，便于 MVP 演示可解释性。"""
    if not contexts:
        return

    with st.expander("查看本次检索命中的资料片段", expanded=False):
        for index, context in enumerate(contexts, start=1):
            distance_text = "未知" if context.distance is None else f"{context.distance:.4f}"
            st.markdown(f"**资料 {index}：{context.source}（切片 {context.chunk_index}，距离 {distance_text}）**")
            st.write(context.content[:800] + ("..." if len(context.content) > 800 else ""))


def _check_glossary_status(settings: dict[str, Any]) -> dict[str, Any]:
    """检查术语表是否可读取。"""
    try:
        terms = load_glossary(settings)
        return {
            "ok": True,
            "message": "术语表读取正常。",
            "count": len(terms),
        }
    except GlossaryError as exc:
        return {
            "ok": False,
            "message": str(exc),
            "count": 0,
        }


def _default_language_index(settings: dict[str, Any]) -> int:
    """根据配置计算目标语言下拉框默认索引。"""
    default_language = settings.get("translate", {}).get("default_target_language", "English")
    try:
        return TARGET_LANGUAGES.index(default_language)
    except ValueError:
        return 0


def _crawl_results_to_csv_text(results: list[Any]) -> str:
    """将采集结果转换为 CSV 文本，供下载按钮使用。"""
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["url", "title", "content", "content_length"])
    for result in results:
        writer.writerow([result.url, result.title, result.content, result.content_length])
    return output.getvalue()


if __name__ == "__main__":
    main()
