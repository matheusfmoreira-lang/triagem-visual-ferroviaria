from io import BytesIO
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from processar_trilhos import (
    classificar_status,
    contar_obstrucoes_criticas,
    detectar_linhas_trilhos,
    detectar_residuos_artificiais,
    detectar_vegetacao_relevante,
    desenhar_resultado_final,
    redimensionar_imagem,
)


NOME_FORMAL = "Protótipo de Visão Computacional para Triagem Visual de Trechos Ferroviários Urbanos"
NOME_CURTO = "Triagem Visual Ferroviária"
PASTA_EXEMPLOS = Path("pacote_piloto_dnit") / "02_resultados_visuais"


st.set_page_config(
    page_title=NOME_FORMAL,
    page_icon="TVF",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CSS = """
<style>
    :root {
        --bg: #F4F7FA;
        --card: #FFFFFF;
        --border: #D8E0EA;
        --text: #0F172A;
        --muted: #475569;
        --blue: #005B9F;
        --blue-light: #E6F2FF;
        --cyan: #00A6C8;
        --green: #16A34A;
        --yellow: #F59E0B;
        --red: #DC2626;
        --soft: #EEF2F6;
    }

    .stApp {
        background: var(--bg);
        color: var(--text);
    }

    header[data-testid="stHeader"] {
        background: rgba(244, 247, 250, 0.92);
        border-bottom: 1px solid var(--border);
    }

    .block-container {
        padding-top: 2.1rem;
        padding-bottom: 2rem;
        max-width: 1220px;
    }

    h1, h2, h3, h4, h5, h6, p, li, label, span {
        color: var(--text);
    }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: var(--muted);
        line-height: 1.55;
    }

    div[data-testid="stTabs"] button[role="tab"] {
        color: var(--text) !important;
        background: transparent !important;
        border-radius: 8px 8px 0 0;
        padding: 0.75rem 1rem;
        font-weight: 700;
    }

    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--blue) !important;
        border-bottom: 3px solid var(--blue) !important;
        background: var(--blue-light) !important;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: var(--blue) !important;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        background-color: #005B9F !important;
        color: #FFFFFF !important;
        border: 1px solid #005B9F !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.2rem !important;
        font-weight: 600 !important;
        min-height: 2.75rem;
        box-shadow: 0 4px 12px rgba(0, 91, 159, 0.18) !important;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background-color: #004A82 !important;
        color: #FFFFFF !important;
        border-color: #004A82 !important;
    }

    div.stButton > button:active,
    div.stButton > button:focus,
    div.stDownloadButton > button:active,
    div.stDownloadButton > button:focus {
        background-color: #004A82 !important;
        color: #FFFFFF !important;
        border-color: #004A82 !important;
        outline: none !important;
    }

    div.stButton > button:disabled,
    div.stDownloadButton > button:disabled {
        background-color: #CBD5E1 !important;
        color: #64748B !important;
        border-color: #CBD5E1 !important;
        box-shadow: none !important;
    }

    div.stButton > button *,
    div.stDownloadButton > button * {
        color: #FFFFFF !important;
    }

    div.stButton > button:disabled *,
    div.stDownloadButton > button:disabled * {
        color: #64748B !important;
    }

    [data-testid="stFileUploader"],
    [data-testid="stSelectbox"],
    [data-testid="stCheckbox"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.85rem;
    }

    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
    }

    .app-header {
        background: linear-gradient(90deg, #FFFFFF 0%, #E6F2FF 100%);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1.35rem 1.45rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    }

    .app-header h1 {
        color: var(--blue);
        font-size: 2rem;
        margin: 0 0 0.3rem 0;
        letter-spacing: 0;
    }

    .app-header h2 {
        color: var(--text);
        font-size: 1.05rem;
        margin: 0 0 0.55rem 0;
        font-weight: 800;
        letter-spacing: 0;
    }

    .app-header p {
        color: var(--muted);
        margin: 0;
        font-size: 0.98rem;
    }

    .info-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem;
        min-height: 136px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    }

    .info-card h3 {
        color: var(--blue);
        font-size: 1.03rem;
        margin: 0 0 0.45rem 0;
    }

    .info-card p {
        color: var(--muted);
        margin: 0;
        font-size: 0.93rem;
    }

    .metric-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.95rem 1rem;
        min-height: 98px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    }

    .metric-title {
        color: var(--muted);
        font-size: 0.84rem;
        font-weight: 800;
        text-transform: uppercase;
    }

    .metric-value {
        color: var(--text);
        font-size: 1.75rem;
        font-weight: 900;
        margin-top: 0.15rem;
    }

    .metric-description {
        color: var(--muted);
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }

    .status-baixo,
    .status-medio,
    .status-alto,
    .status-erro {
        display: inline-block;
        border-radius: 999px;
        color: #FFFFFF;
        font-size: 0.82rem;
        font-weight: 900;
        padding: 0.35rem 0.75rem;
        min-width: 82px;
        text-align: center;
    }

    .status-baixo { background: var(--green); }
    .status-medio { background: var(--yellow); color: #111827; }
    .status-alto { background: var(--red); }
    .status-erro { background: #64748B; }

    .section-title {
        color: var(--blue);
        font-size: 1.35rem;
        font-weight: 900;
        margin: 1.1rem 0 0.4rem 0;
    }

    .section-subtitle {
        color: var(--muted);
        font-size: 0.98rem;
        margin-bottom: 0.85rem;
    }

    .soft-panel {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 1rem;
    }

    .example-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    }

    .result-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 1rem 1.1rem;
        margin: 0.9rem 0 1rem 0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    }

    .file-name {
        color: var(--text);
        font-weight: 900;
        font-size: 1rem;
        overflow-wrap: anywhere;
        margin-bottom: 0.35rem;
    }

    .result-meta {
        color: var(--muted);
        font-size: 0.9rem;
        margin: 0.25rem 0 0.7rem 0;
    }

    .interpretation {
        background: var(--soft);
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--muted);
        font-size: 0.9rem;
        padding: 0.75rem 0.85rem;
        margin: 0.7rem 0 0.2rem 0;
    }

    .image-label {
        color: var(--blue);
        font-size: 0.84rem;
        font-weight: 900;
        text-transform: uppercase;
        margin: 0.2rem 0 0.4rem 0;
    }

    .compact-metrics {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.6;
        margin-top: 0.4rem;
    }

    .footer-note {
        color: var(--muted);
        border-top: 1px solid var(--border);
        margin-top: 1.5rem;
        padding-top: 0.9rem;
        font-size: 0.92rem;
    }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def bgr_para_rgb(imagem):
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)


def codificar_jpg(imagem_bgr):
    ok, buffer = cv2.imencode(".jpg", imagem_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buffer.tobytes() if ok else b""


def nome_seguro(nome):
    base = Path(nome).stem
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", base).strip("_")
    return base or "imagem"


def tipo_processamento(tipo_captura):
    return "tradicional" if tipo_captura == "Levantamento tradicional" else "drone"


def status_label(status):
    if status == "MEDIO":
        return "MÉDIO"
    return status


def status_class(status):
    return {
        "BAIXO": "status-baixo",
        "MEDIO": "status-medio",
        "ALTO": "status-alto",
        "ERRO": "status-erro",
    }.get(status, "status-erro")


def status_badge_html(status):
    return f'<span class="{status_class(status)}">{status_label(status)}</span>'


def render_header():
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{NOME_CURTO}</h1>
            <h2>{NOME_FORMAL}</h2>
            <p>Sistema exploratório para apoio à triagem visual de imagens ferroviárias urbanas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(titulo, texto):
    st.markdown(
        f"""
        <div class="info-card">
            <h3>{titulo}</h3>
            <p>{texto}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(titulo, valor, descricao=None):
    descricao_html = f'<div class="metric-description">{descricao}</div>' if descricao else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{titulo}</div>
            <div class="metric-value">{valor}</div>
            {descricao_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status):
    st.markdown(status_badge_html(status), unsafe_allow_html=True)


def processar_imagem_upload(uploaded_file, tipo_captura):
    dados = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError("arquivo de imagem inválido")

    imagem = redimensionar_imagem(imagem)
    tipo = tipo_processamento(tipo_captura)
    dados_linhas = detectar_linhas_trilhos(imagem, tipo)
    _, regioes_vegetacao, debug_vegetacao = detectar_vegetacao_relevante(imagem, dados_linhas["mascara_roi"], tipo)
    _, regioes_residuos, debug_residuos = detectar_residuos_artificiais(imagem, dados_linhas["mascara_roi"], tipo)
    obstrucoes = contar_obstrucoes_criticas(
        regioes_vegetacao,
        regioes_residuos,
        tipo,
        dados_linhas["linhas_filtradas"],
    )
    resultado_final = desenhar_resultado_final(imagem, dados_linhas, regioes_vegetacao, regioes_residuos, obstrucoes)

    metricas = {
        "arquivo": uploaded_file.name,
        "tipo_captura": tipo_captura,
        "linhas_filtradas": len(dados_linhas["linhas_filtradas"]),
        "vegetacao_relevante": len(regioes_vegetacao),
        "residuos_relevantes": len(regioes_residuos),
        "obstrucoes_criticas": obstrucoes,
    }
    metricas["status_preliminar"] = classificar_status(
        tipo,
        metricas["linhas_filtradas"],
        metricas["vegetacao_relevante"],
        metricas["residuos_relevantes"],
        metricas["obstrucoes_criticas"],
    )
    metricas["erro"] = ""

    vegetacao_residuos = debug_vegetacao.copy()
    diferenca_residuos = cv2.absdiff(debug_residuos, imagem)
    mascara_residuos = cv2.cvtColor(diferenca_residuos, cv2.COLOR_BGR2GRAY)
    vegetacao_residuos[mascara_residuos > 8] = debug_residuos[mascara_residuos > 8]

    imagens = {
        "Original": imagem,
        "Linhas filtradas": dados_linhas["debug_linhas_filtradas"],
        "ROI dos trilhos": dados_linhas["debug_roi"],
        "Vegetação/resíduos": vegetacao_residuos,
        "Resultado final": resultado_final,
    }

    bytes_imagens = {
        "original": codificar_jpg(imagem),
        "resultado_final": codificar_jpg(resultado_final),
        "roi_trilhos": codificar_jpg(dados_linhas["debug_roi"]),
        "linhas_filtradas": codificar_jpg(dados_linhas["debug_linhas_filtradas"]),
        "vegetacao_residuos": codificar_jpg(vegetacao_residuos),
    }

    return {"metricas": metricas, "imagens": imagens, "bytes": bytes_imagens}


def processar_lote_imagens(uploaded_files, tipo_captura):
    resultados = []
    progress = st.progress(0)
    status_text = st.empty()
    total = len(uploaded_files)

    for i, arquivo in enumerate(uploaded_files):
        status_text.info(f"Processando {arquivo.name} ({i + 1}/{total})...")
        try:
            resultado = processar_imagem_upload(arquivo, tipo_captura)
            metricas = resultado["metricas"]
            metricas["bytes"] = resultado["bytes"]
            resultados.append(metricas)
        except Exception:
            resultados.append(
                {
                    "arquivo": arquivo.name,
                    "tipo_captura": tipo_captura,
                    "linhas_filtradas": 0,
                    "vegetacao_relevante": 0,
                    "residuos_relevantes": 0,
                    "obstrucoes_criticas": 0,
                    "status_preliminar": "ERRO",
                    "erro": "Não foi possível processar a imagem. Verifique o arquivo enviado e tente novamente.",
                    "bytes": {},
                }
            )
        progress.progress((i + 1) / total)

    status_text.success("Análise em lote concluída.")
    return resultados


def resultados_para_dataframe(resultados):
    linhas = []
    for item in resultados:
        linhas.append(
            {
                "Arquivo": item.get("arquivo", ""),
                "Tipo de captura": item.get("tipo_captura", ""),
                "Linhas filtradas": item.get("linhas_filtradas", 0),
                "Vegetação relevante": item.get("vegetacao_relevante", 0),
                "Resíduos relevantes": item.get("residuos_relevantes", 0),
                "Obstruções críticas": item.get("obstrucoes_criticas", 0),
                "Status preliminar": status_label(item.get("status_preliminar", "")),
                "Erro": item.get("erro", ""),
            }
        )
    return pd.DataFrame(linhas)


def gerar_csv_resultados(resultados):
    return resultados_para_dataframe(resultados).to_csv(index=False).encode("utf-8-sig")


def gerar_zip_resultados(resultados):
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for item in resultados:
            if item.get("status_preliminar") == "ERRO":
                continue

            base = nome_seguro(item.get("arquivo", "imagem"))
            for nome, conteudo in item.get("bytes", {}).items():
                if conteudo:
                    zip_file.writestr(f"{base}/{nome}.jpg", conteudo)
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def mostrar_comparacao_imagens(original, resultado_final):
    col_original, col_final = st.columns(2)
    with col_original:
        st.markdown('<div class="image-label">Imagem original</div>', unsafe_allow_html=True)
        st.image(bgr_para_rgb(original), use_container_width=True)
    with col_final:
        st.markdown('<div class="image-label">Resultado final processado</div>', unsafe_allow_html=True)
        st.image(bgr_para_rgb(resultado_final), use_container_width=True)


def mostrar_comparacao_bytes(original_bytes, resultado_bytes):
    col_original, col_final = st.columns(2)
    with col_original:
        st.markdown('<div class="image-label">Imagem original</div>', unsafe_allow_html=True)
        if original_bytes:
            st.image(original_bytes, use_container_width=True)
        else:
            st.info("Imagem original não localizada para este exemplo.")
    with col_final:
        st.markdown('<div class="image-label">Resultado final processado</div>', unsafe_allow_html=True)
        st.image(resultado_bytes, use_container_width=True)


def mostrar_resultados_individuais(resultado):
    metricas = resultado["metricas"]
    imagens = resultado["imagens"]

    render_section_title("Comparação visual", "A leitura principal prioriza a imagem enviada e o resultado final processado.")
    mostrar_comparacao_imagens(imagens["Original"], imagens["Resultado final"])

    render_section_title("Indicadores da análise")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_metric_card("Linhas filtradas", metricas["linhas_filtradas"])
    with col2:
        render_metric_card("Vegetação relevante", metricas["vegetacao_relevante"])
    with col3:
        render_metric_card("Resíduos relevantes", metricas["residuos_relevantes"])
    with col4:
        render_metric_card("Obstruções críticas", metricas["obstrucoes_criticas"])
    with col5:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Status preliminar</div>
                <div style="margin-top:0.85rem;">{status_badge_html(metricas["status_preliminar"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Ver detalhes técnicos"):
        tabs = st.tabs(["Linhas filtradas", "ROI dos trilhos", "Vegetação/resíduos"])
        detalhes = [
            ("Linhas filtradas", imagens["Linhas filtradas"]),
            ("ROI dos trilhos", imagens["ROI dos trilhos"]),
            ("Vegetação/resíduos", imagens["Vegetação/resíduos"]),
        ]
        for tab, (nome, imagem) in zip(tabs, detalhes):
            with tab:
                st.image(bgr_para_rgb(imagem), caption=nome, use_container_width=True)

    col_download1, col_download2 = st.columns(2)
    with col_download1:
        st.download_button(
            "Baixar imagem final",
            data=resultado["bytes"]["resultado_final"],
            file_name="triagem_visual_ferroviaria_resultado_final.jpg",
            mime="image/jpeg",
        )
    with col_download2:
        st.download_button(
            "Baixar CSV da análise",
            data=gerar_csv_resultados([metricas]),
            file_name="triagem_visual_ferroviaria_analise_individual.csv",
            mime="text/csv",
        )


def mostrar_tabela_lote(resultados):
    df = resultados_para_dataframe(resultados)
    st.dataframe(df, use_container_width=True, hide_index=True)


def mostrar_card_lote(item):
    bytes_imagens = item.get("bytes", {})
    st.markdown(
        f"""
        <div class="result-card">
            <div class="file-name">{item.get("arquivo", "Imagem processada")}</div>
            <div class="result-meta">
                Tipo: <strong>{item.get("tipo_captura", "-")}</strong> &nbsp;|&nbsp;
                Status: {status_badge_html(item.get("status_preliminar", "ERRO"))}
            </div>
            <div class="compact-metrics">
                Linhas filtradas: <strong>{item.get("linhas_filtradas", 0)}</strong> &nbsp;|&nbsp;
                Vegetação relevante: <strong>{item.get("vegetacao_relevante", 0)}</strong> &nbsp;|&nbsp;
                Resíduos relevantes: <strong>{item.get("residuos_relevantes", 0)}</strong> &nbsp;|&nbsp;
                Obstruções críticas: <strong>{item.get("obstrucoes_criticas", 0)}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    mostrar_comparacao_bytes(bytes_imagens.get("original"), bytes_imagens.get("resultado_final"))
    with st.expander("Ver detalhes técnicos"):
        tabs = st.tabs(["Linhas filtradas", "ROI", "Vegetação/resíduos"])
        detalhes = [
            ("Linhas filtradas", bytes_imagens.get("linhas_filtradas")),
            ("ROI", bytes_imagens.get("roi_trilhos")),
            ("Vegetação/resíduos", bytes_imagens.get("vegetacao_residuos")),
        ]
        for tab, (nome, conteudo) in zip(tabs, detalhes):
            with tab:
                if conteudo:
                    st.image(conteudo, caption=nome, use_container_width=True)
                else:
                    st.info("Arquivo técnico não disponível para esta imagem.")


def mostrar_galeria_lote(resultados, limite=10):
    processados = [item for item in resultados if item.get("status_preliminar") != "ERRO"]
    if not processados:
        st.info("Nenhuma imagem processada com sucesso para exibir na galeria.")
        return

    render_section_title("Galeria resumida do lote", "Comparação visual dos primeiros resultados processados.")
    for item in processados[:limite]:
        mostrar_card_lote(item)

    if len(processados) > limite:
        st.info(
            f"Exibindo apenas os {limite} primeiros cards para manter o app leve. "
            "O CSV e o ZIP contêm o lote completo."
        )


def render_section_title(titulo, subtitulo=None):
    st.markdown(f'<div class="section-title">{titulo}</div>', unsafe_allow_html=True)
    if subtitulo:
        st.markdown(f'<div class="section-subtitle">{subtitulo}</div>', unsafe_allow_html=True)


def aba_inicio():
    render_header()

    render_section_title("Visão geral do projeto")
    st.markdown(
        """
        O projeto demonstra uma abordagem exploratória de visão computacional aplicada à triagem visual
        de imagens ferroviárias urbanas. A proposta é apoiar a organização inicial de evidências visuais,
        destacando elementos que podem merecer revisão posterior por equipe técnica.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        render_info_card(
            "Imagens tradicionais",
            "Mais adequadas para observar detalhes próximos aos trilhos, como vegetação, resíduos, dormentes, lastro e obstruções locais.",
        )
    with col2:
        render_info_card(
            "Imagens de drone",
            "Mais adequadas para análise contextual, continuidade visual da via e identificação de interferências maiores no entorno.",
        )
    with col3:
        render_info_card(
            "Saída do protótipo",
            "Gera marcações visuais, regiões de interesse, status preliminar e arquivos de resultado.",
        )

    render_section_title("Resultados preliminares", "Foram processadas 190 imagens no piloto.")
    col_a, col_b, col_c, col_d, col_e, col_f = st.columns(6)
    dados = [
        (col_a, "Baixo/tradicional", 64),
        (col_b, "Baixo/drone", 92),
        (col_c, "Médio/tradicional", 16),
        (col_d, "Médio/drone", 10),
        (col_e, "Alto/tradicional", 7),
        (col_f, "Alto/drone", 1),
    ]
    for coluna, titulo, valor in dados:
        with coluna:
            render_metric_card(titulo, valor)

    st.markdown('<div class="footer-note">Criado por Matheus Felix Moreira</div>', unsafe_allow_html=True)


def aba_nova_analise():
    render_header()
    render_section_title(
        "Nova análise individual",
        "Envie uma imagem ferroviária para executar uma análise exploratória com a lógica atual do protótipo.",
    )

    col_upload, col_tipo = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Enviar imagem ferroviária",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
            key="upload_individual",
        )
    with col_tipo:
        tipo_captura = st.selectbox(
            "Tipo de captura",
            ["Levantamento tradicional", "Drone 20 m", "Drone 30 m"],
            key="tipo_individual",
        )

    executar = st.button("Executar análise", key="btn_individual")
    if executar:
        if uploaded_file is None:
            st.warning("Envie uma imagem antes de executar a análise.")
            return
        with st.spinner("Processando imagem..."):
            try:
                st.session_state["resultado_individual"] = processar_imagem_upload(uploaded_file, tipo_captura)
            except Exception:
                st.error("Não foi possível processar a imagem. Verifique o arquivo enviado e tente novamente.")
                return

    if "resultado_individual" in st.session_state:
        mostrar_resultados_individuais(st.session_state["resultado_individual"])


def aba_lote():
    render_header()
    render_section_title(
        "Análise em lote",
        "Envie várias imagens ferroviárias para processar todas de uma vez e baixar relatórios consolidados.",
    )

    col_upload, col_tipo = st.columns([2, 1])
    with col_upload:
        uploaded_files = st.file_uploader(
            "Enviar lote de imagens ferroviárias",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="upload_lote",
        )
    with col_tipo:
        tipo_captura = st.selectbox(
            "Tipo de captura do lote",
            ["Levantamento tradicional", "Drone 20 m", "Drone 30 m"],
            key="tipo_lote",
        )

    st.checkbox("Usar mesmo tipo de captura para todas as imagens", value=True, disabled=True)
    executar = st.button("Executar análise em lote", key="btn_lote")

    if executar:
        if not uploaded_files:
            st.warning("Envie ao menos uma imagem antes de executar a análise em lote.")
            return

        with st.spinner("Processando lote..."):
            st.session_state["resultados_lote"] = processar_lote_imagens(uploaded_files, tipo_captura)

    resultados = st.session_state.get("resultados_lote", [])
    if resultados:
        total = len(resultados)
        erros = sum(1 for item in resultados if item.get("status_preliminar") == "ERRO")
        sucesso = total - erros
        baixo = sum(1 for item in resultados if item.get("status_preliminar") == "BAIXO")
        medio = sum(1 for item in resultados if item.get("status_preliminar") == "MEDIO")
        alto = sum(1 for item in resultados if item.get("status_preliminar") == "ALTO")

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        for coluna, titulo, valor in [
            (col1, "Total", total),
            (col2, "Sucesso", sucesso),
            (col3, "Erros", erros),
            (col4, "Baixo", baixo),
            (col5, "Médio", medio),
            (col6, "Alto", alto),
        ]:
            with coluna:
                render_metric_card(titulo, valor)

        render_section_title("Tabela de resultados")
        mostrar_tabela_lote(resultados)

        col_download1, col_download2 = st.columns(2)
        with col_download1:
            st.download_button(
                "Baixar CSV do lote",
                data=gerar_csv_resultados(resultados),
                file_name="relatorio_lote_triagem_visual_ferroviaria.csv",
                mime="text/csv",
            )
        with col_download2:
            st.download_button(
                "Baixar ZIP com imagens processadas",
                data=gerar_zip_resultados(resultados),
                file_name="resultados_lote_triagem_visual_ferroviaria.zip",
                mime="application/zip",
            )

        mostrar_galeria_lote(resultados, limite=10)


def buscar_exemplos(status, limite=3):
    pasta = PASTA_EXEMPLOS / "melhores_exemplos" / status
    if not pasta.exists():
        pasta = PASTA_EXEMPLOS / status
    if not pasta.exists():
        return []
    return sorted(pasta.glob("*resultado_final.jpg"))[:limite]


def extrair_base_exemplo(caminho):
    base = caminho.stem
    sufixos = [
        "_resultado_final",
        "_regioes_suspeitas",
        "_debug_linhas_filtradas",
        "_debug_roi_trilhos",
        "_debug_roi_estreita",
        "_debug_roi",
        "_debug_vegetacao",
        "_debug_residuos",
        "_vegetacao",
        "_linhas_trilhos",
    ]
    for sufixo in sufixos:
        if base.lower().endswith(sufixo):
            return base[: -len(sufixo)]
    return base


def localizar_arquivo_exemplo(base, marcadores):
    pastas = [PASTA_EXEMPLOS, Path("resultados")]
    base_normalizada = base.lower()
    candidatos = []
    for pasta in pastas:
        if not pasta.exists():
            continue
        for caminho in pasta.rglob("*.jpg"):
            nome = caminho.stem.lower()
            if base_normalizada in nome and any(marcador in nome for marcador in marcadores):
                candidatos.append(caminho)
    return sorted(candidatos, key=lambda item: len(str(item)))[0] if candidatos else None


def inferir_tipo_exemplo(caminho):
    nome = caminho.name.lower()
    if "dji" in nome or "drone" in str(caminho).lower():
        return "Drone"
    return "Levantamento tradicional"


def interpretar_status(status):
    return {
        "baixo": "Trecho com poucas evidências visuais de interferência relevante na faixa analisada.",
        "medio": "Trecho com sinais visuais intermediários, sugerindo atenção para vegetação, resíduos ou visibilidade parcial.",
        "alto": "Trecho com maior concentração de elementos suspeitos, recomendando priorização de análise técnica.",
    }.get(status, "Exemplo processado pelo protótipo.")


def render_exemplo_card(caminho, status):
    base = extrair_base_exemplo(caminho)
    original = localizar_arquivo_exemplo(base, ["original"])
    linhas = localizar_arquivo_exemplo(base, ["debug_linhas_filtradas", "linhas_trilhos"])
    roi = localizar_arquivo_exemplo(base, ["debug_roi", "debug_roi_trilhos", "debug_roi_estreita"])
    vegetacao = localizar_arquivo_exemplo(base, ["debug_vegetacao", "debug_residuos", "vegetacao"])
    status_codigo = status.upper() if status != "medio" else "MEDIO"

    st.markdown(
        f"""
        <div class="example-card">
            <div class="file-name">{caminho.name}</div>
            <div class="result-meta">
                Tipo: <strong>{inferir_tipo_exemplo(caminho)}</strong> &nbsp;|&nbsp;
                Status preliminar: {status_badge_html(status_codigo)}
            </div>
            <div class="interpretation">{interpretar_status(status)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_original, col_final = st.columns(2)
    with col_original:
        st.markdown('<div class="image-label">Imagem original</div>', unsafe_allow_html=True)
        if original:
            st.image(str(original), use_container_width=True)
        else:
            st.info("Imagem original não localizada para este exemplo.")
    with col_final:
        st.markdown('<div class="image-label">Resultado final processado</div>', unsafe_allow_html=True)
        st.image(str(caminho), use_container_width=True)

    with st.expander("Ver detalhes técnicos"):
        tabs = st.tabs(["Linhas filtradas", "ROI dos trilhos", "Vegetação/resíduos"])
        detalhes = [
            ("Linhas filtradas", linhas),
            ("ROI dos trilhos", roi),
            ("Vegetação/resíduos", vegetacao),
        ]
        for tab, (titulo, detalhe) in zip(tabs, detalhes):
            with tab:
                if detalhe:
                    st.image(str(detalhe), caption=titulo, use_container_width=True)
                else:
                    st.info("Arquivo técnico não disponível para este exemplo.")


def aba_resultados_piloto():
    render_header()
    render_section_title("Resultados piloto", "Amostra reduzida de exemplos processados, sem carregar todo o acervo.")

    if not PASTA_EXEMPLOS.exists():
        st.info("A pasta de exemplos processados não foi encontrada.")
        return

    secoes = [
        ("baixo", "Exemplos com baixo nível de atenção"),
        ("medio", "Exemplos com médio nível de atenção"),
        ("alto", "Exemplos com alto nível de atenção"),
    ]
    for status, titulo in secoes:
        st.subheader(titulo)
        exemplos = buscar_exemplos(status)
        if not exemplos:
            st.info(f"Nenhum exemplo disponível para {titulo.lower()}.")
            continue
        for caminho in exemplos[:3]:
            render_exemplo_card(caminho, status)


def aba_metodologia():
    render_header()
    render_section_title("Objetivo metodológico")
    st.markdown(
        """
        A metodologia busca demonstrar como técnicas clássicas de processamento de imagens podem apoiar
        a triagem visual preliminar de trechos ferroviários urbanos, sem emitir diagnóstico técnico.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        render_info_card(
            "Segmentação",
            "Segmentação é o processo de separar regiões da imagem com características semelhantes, como áreas verdes, regiões de interesse ou possíveis resíduos.",
        )
    with col2:
        render_info_card(
            "Detecção",
            "Detecção é o processo de interpretar essas regiões para localizar possíveis ocorrências, como vegetação relevante, resíduos ou obstruções próximas à via.",
        )

    render_section_title("Fluxo do processamento")
    st.markdown(
        """
        <div class="soft-panel" style="text-align:center;font-weight:800;color:#0F172A;line-height:1.9;">
        Imagem<br>
        ↓<br>
        Pré-processamento<br>
        ↓<br>
        Detecção de linhas prováveis<br>
        ↓<br>
        Região de interesse<br>
        ↓<br>
        Segmentação de vegetação<br>
        ↓<br>
        Detecção preliminar de resíduos e obstruções<br>
        ↓<br>
        Status preliminar
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("Modos de análise")
    st.markdown(
        """
        - **Levantamento tradicional:** prioriza detalhes próximos aos trilhos, vegetação local, resíduos e obstruções.
        - **Drone:** prioriza leitura contextual, continuidade visual da via e grandes interferências na região dos trilhos.
        """
    )
    st.caption(
        "Observação: este sistema é um protótipo exploratório e não substitui inspeção técnica ferroviária."
    )


def main():
    abas = st.tabs(["Início", "Nova análise", "Análise em lote", "Resultados piloto", "Metodologia"])
    with abas[0]:
        aba_inicio()
    with abas[1]:
        aba_nova_analise()
    with abas[2]:
        aba_lote()
    with abas[3]:
        aba_resultados_piloto()
    with abas[4]:
        aba_metodologia()


if __name__ == "__main__":
    main()
