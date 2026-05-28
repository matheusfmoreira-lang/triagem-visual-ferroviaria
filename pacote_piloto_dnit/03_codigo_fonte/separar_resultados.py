from pathlib import Path
import re
import shutil

import pandas as pd


CAMINHO_CSV = Path("resultados") / "relatorio_processamento.csv"
PASTA_SAIDA = Path("resultados_separados")
ARQUIVOS_PARA_COPIAR = [
    "caminho_resultado_final",
    "caminho_debug_roi",
    "caminho_debug_vegetacao",
    "caminho_debug_residuos",
]
STATUS_VALIDOS = ("BAIXO", "MEDIO", "ALTO")
TIPOS_VALIDOS = ("tradicional", "drone")
QUANTIDADE_MELHORES = 5
LIMPAR_SAIDA_ANTES_DE_COPIAR = True


def nome_seguro(texto):
    texto = str(texto).strip()
    texto = re.sub(r'[<>:"/\\|?*]+', "_", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto[:180]


def criar_estrutura():
    if LIMPAR_SAIDA_ANTES_DE_COPIAR and PASTA_SAIDA.exists():
        shutil.rmtree(PASTA_SAIDA)

    for status in STATUS_VALIDOS:
        for tipo in TIPOS_VALIDOS:
            (PASTA_SAIDA / status / tipo).mkdir(parents=True, exist_ok=True)

    for status in STATUS_VALIDOS:
        (PASTA_SAIDA / "melhores_exemplos" / status.lower()).mkdir(parents=True, exist_ok=True)


def caminho_destino_linha(linha, coluna, pasta_destino):
    origem = Path(str(linha[coluna]))
    nome_base = nome_seguro(Path(str(linha["nome_arquivo"])).stem)
    sufixo = coluna.replace("caminho_", "")
    return pasta_destino / f"{nome_base}_{sufixo}{origem.suffix}"


def copiar_arquivo(origem, destino):
    origem = Path(str(origem))
    if not origem.exists():
        return False

    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(origem, destino)
    return True


def copiar_linha(linha, pasta_destino):
    copiados = 0
    ausentes = 0

    for coluna in ARQUIVOS_PARA_COPIAR:
        if coluna not in linha.index:
            ausentes += 1
            continue

        origem = Path(str(linha[coluna]))
        destino = caminho_destino_linha(linha, coluna, pasta_destino)

        if copiar_arquivo(origem, destino):
            copiados += 1
        else:
            ausentes += 1

    return copiados, ausentes


def preparar_dados(df):
    df = df.copy()
    df["status_preliminar"] = df["status_preliminar"].astype(str).str.upper().str.strip()
    df["tipo_captura"] = df["tipo_captura"].astype(str).str.lower().str.strip()

    for coluna in (
        "linhas_filtradas",
        "vegetacao_relevante",
        "residuos_relevantes",
        "obstrucoes_criticas",
        "vegetacao_percentual_roi",
        "regioes_suspeitas",
    ):
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce").fillna(0)

    if "vegetacao_relevante" not in df.columns:
        df["vegetacao_relevante"] = 0
    if "residuos_relevantes" not in df.columns:
        df["residuos_relevantes"] = df["regioes_suspeitas"] if "regioes_suspeitas" in df.columns else 0
    if "obstrucoes_criticas" not in df.columns:
        df["obstrucoes_criticas"] = 0

    return df


def selecionar_melhores_exemplos(df, status):
    subset = df[df["status_preliminar"] == status].copy()

    if subset.empty:
        return subset

    if status == "BAIXO":
        subset["pontuacao"] = (
            subset["vegetacao_relevante"] * 10
            + subset["residuos_relevantes"] * 5
            + subset["obstrucoes_criticas"] * 20
            + (subset["linhas_filtradas"] == 0).astype(int) * 2
        )
        return subset.sort_values(["pontuacao", "linhas_filtradas"], ascending=[True, False]).head(QUANTIDADE_MELHORES)

    if status == "MEDIO":
        subset["pontuacao"] = (
            (subset["vegetacao_relevante"] - 2).abs()
            + (subset["residuos_relevantes"] - 3).abs()
            + subset["obstrucoes_criticas"] * 2
        )
        return subset.sort_values(["pontuacao", "linhas_filtradas"], ascending=[True, False]).head(QUANTIDADE_MELHORES)

    subset["pontuacao"] = (
        subset["obstrucoes_criticas"] * 20
        + subset["vegetacao_relevante"] * 4
        + subset["residuos_relevantes"] * 3
    )
    return subset.sort_values(["pontuacao", "linhas_filtradas"], ascending=[False, False]).head(QUANTIDADE_MELHORES)


def processar_separacao():
    if not CAMINHO_CSV.exists():
        mensagem = f"CSV nao encontrado: {CAMINHO_CSV}"
        print(mensagem)
        return mensagem

    criar_estrutura()
    df = preparar_dados(pd.read_csv(CAMINHO_CSV))

    linhas_processadas = 0
    arquivos_copiados = 0
    arquivos_ausentes = 0
    contagem_por_grupo = {}

    for _, linha in df.iterrows():
        status = linha["status_preliminar"]
        tipo = linha["tipo_captura"]

        if status not in STATUS_VALIDOS or tipo not in TIPOS_VALIDOS:
            continue

        pasta_destino = PASTA_SAIDA / status / tipo
        copiados, ausentes = copiar_linha(linha, pasta_destino)

        linhas_processadas += 1
        arquivos_copiados += copiados
        arquivos_ausentes += ausentes
        contagem_por_grupo[(status, tipo)] = contagem_por_grupo.get((status, tipo), 0) + 1

    melhores_copiados = 0
    melhores_ausentes = 0
    melhores_por_status = {}

    for status in STATUS_VALIDOS:
        melhores = selecionar_melhores_exemplos(df, status)
        melhores_por_status[status] = len(melhores)

        pasta_destino = PASTA_SAIDA / "melhores_exemplos" / status.lower()
        for _, linha in melhores.iterrows():
            copiados, ausentes = copiar_linha(linha, pasta_destino)
            melhores_copiados += copiados
            melhores_ausentes += ausentes

    linhas_resumo = [
        "Resumo da separacao dos resultados",
        "=" * 38,
        f"CSV lido: {CAMINHO_CSV}",
        f"Pasta de saida: {PASTA_SAIDA}",
        f"Linhas processadas: {linhas_processadas}",
        f"Arquivos copiados: {arquivos_copiados}",
        f"Arquivos ausentes ignorados: {arquivos_ausentes}",
        "",
        "Por status e tipo:",
    ]

    for status in STATUS_VALIDOS:
        for tipo in TIPOS_VALIDOS:
            linhas_resumo.append(f"- {status}/{tipo}: {contagem_por_grupo.get((status, tipo), 0)} imagem(ns)")

    linhas_resumo.extend(
        [
            "",
            "Melhores exemplos:",
            f"- BAIXO: {melhores_por_status.get('BAIXO', 0)} exemplo(s)",
            f"- MEDIO: {melhores_por_status.get('MEDIO', 0)} exemplo(s)",
            f"- ALTO: {melhores_por_status.get('ALTO', 0)} exemplo(s)",
            f"Arquivos de melhores exemplos copiados: {melhores_copiados}",
            f"Arquivos de melhores exemplos ausentes ignorados: {melhores_ausentes}",
        ]
    )

    resumo = "\n".join(linhas_resumo)
    caminho_resumo = PASTA_SAIDA / "resumo_separacao.txt"
    caminho_resumo.write_text(resumo, encoding="utf-8")
    print(resumo)
    return resumo


if __name__ == "__main__":
    processar_separacao()
