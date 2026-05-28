import csv
from pathlib import Path

import cv2
import numpy as np


# Protótipo de Visão Computacional para Triagem Visual de Trechos Ferroviários Urbanos - prototipo exploratorio.
# O sistema identifica regiões visualmente suspeitas para apoio à triagem. Não substitui inspeção técnica ferroviária.
# Imagens de drone ajudam na visao geral; imagens tradicionais ajudam nos detalhes proximos aos trilhos.

LARGURA_MAXIMA = 1400
CANNY_BAIXO = 80
CANNY_ALTO = 200
HOUGH_THRESHOLD = 110
HOUGH_MIN_LINE_LENGTH_TRADICIONAL = 180
HOUGH_MIN_LINE_LENGTH_DRONE = 300
HOUGH_MAX_LINE_GAP = 25
MAX_LINHAS_TRADICIONAL = 12
MAX_LINHAS_DRONE = 20
MAX_REGIOES_RESIDUOS = 8
ESPESSURA_ROI_TRADICIONAL = 65
ESPESSURA_ROI_DRONE = 35
AREA_VEGETACAO_TRADICIONAL = 1200
AREA_VEGETACAO_DRONE = 1800
AREA_RESIDUO_TRADICIONAL = 1800
AREA_RESIDUO_DRONE = 3500
AREA_CRITICA_TRADICIONAL = 12000
AREA_CRITICA_DRONE = 18000
SOBREPOSICAO_VERDE_LINHA_MAX = 0.40
TOLERANCIA_ANGULO_GRAUS = 15
TOLERANCIA_ANGULO_REDUNDANTE = 8
DISTANCIA_REDUNDANTE_PIXELS = 35
MAX_CANDIDATAS_TRADICIONAL = 120
MAX_CANDIDATAS_DRONE = 180

PASTA_IMAGENS = Path("imagens")
PASTA_RESULTADOS = Path("resultados")
CAMINHO_CSV = PASTA_RESULTADOS / "relatorio_processamento.csv"
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

COR_VERDE = (0, 180, 0)
COR_LARANJA = (0, 140, 255)
COR_VERMELHO = (0, 0, 255)
COR_CIANO = (255, 255, 0)
COR_ROSA = (255, 0, 255)


def carregar_imagem(caminho):
    caminho = Path(caminho)
    imagem = cv2.imread(str(caminho))

    if imagem is None:
        dados = np.fromfile(str(caminho), dtype=np.uint8)
        if dados.size:
            imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)

    if imagem is None:
        print(f"[erro] Nao foi possivel ler a imagem: {caminho}")
        return None

    return imagem


def redimensionar_imagem(imagem, largura_maxima=LARGURA_MAXIMA):
    altura, largura = imagem.shape[:2]
    if largura <= largura_maxima:
        return imagem.copy()

    proporcao = largura_maxima / float(largura)
    nova_altura = int(altura * proporcao)
    return cv2.resize(imagem, (largura_maxima, nova_altura), interpolation=cv2.INTER_AREA)


def calcular_angulo_linha(x1, y1, x2, y2):
    angulo = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
    if angulo < 0:
        angulo += 180
    return angulo


def distancia_angular(a, b):
    diferenca = abs(a - b) % 180
    return min(diferenca, 180 - diferenca)


def criar_mascara_verde(imagem):
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, np.array([35, 40, 40], dtype=np.uint8), np.array([85, 255, 255], dtype=np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, iterations=1)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mascara


def filtrar_linhas_por_orientacao(linhas):
    if not linhas:
        return []

    tamanho_bin = 10
    grupos = {}
    for linha in linhas:
        bin_angulo = int(round(linha["angulo"] / tamanho_bin) * tamanho_bin) % 180
        grupos.setdefault(bin_angulo, []).append(linha)

    grupo_dominante = max(grupos.values(), key=lambda grupo: (len(grupo), sum(l["comprimento"] for l in grupo)))
    soma_comprimento = sum(linha["comprimento"] for linha in grupo_dominante)
    angulo_dominante = sum(linha["angulo"] * linha["comprimento"] for linha in grupo_dominante) / soma_comprimento

    return [linha for linha in linhas if distancia_angular(linha["angulo"], angulo_dominante) <= TOLERANCIA_ANGULO_GRAUS]


def reduzir_linhas_redundantes(linhas, limite_candidatas):
    linhas_reduzidas = []

    for linha in linhas:
        x_meio = (linha["x1"] + linha["x2"]) / 2
        y_meio = (linha["y1"] + linha["y2"]) / 2
        redundante = False

        for aceita in linhas_reduzidas:
            x_meio_aceita = (aceita["x1"] + aceita["x2"]) / 2
            y_meio_aceita = (aceita["y1"] + aceita["y2"]) / 2
            distancia = np.hypot(x_meio - x_meio_aceita, y_meio - y_meio_aceita)

            if (
                distancia < DISTANCIA_REDUNDANTE_PIXELS
                and distancia_angular(linha["angulo"], aceita["angulo"]) < TOLERANCIA_ANGULO_REDUNDANTE
            ):
                redundante = True
                break

        if redundante:
            continue

        linhas_reduzidas.append(linha)
        if len(linhas_reduzidas) >= limite_candidatas:
            break

    return linhas_reduzidas


def sobreposicao_linha_mascara(linha, mascara):
    mascara_linha = np.zeros(mascara.shape[:2], dtype=np.uint8)
    cv2.line(mascara_linha, (linha["x1"], linha["y1"]), (linha["x2"], linha["y2"]), 255, 5)
    pixels_linha = cv2.countNonZero(mascara_linha)
    if pixels_linha == 0:
        return 0.0
    pixels_verdes = cv2.countNonZero(cv2.bitwise_and(mascara_linha, mascara))
    return pixels_verdes / pixels_linha


def desenhar_linhas(imagem, linhas, cor=COR_CIANO, espessura=3):
    saida = imagem.copy()
    for linha in linhas:
        cv2.line(saida, (linha["x1"], linha["y1"]), (linha["x2"], linha["y2"]), cor, espessura)
    return saida


def criar_mascara_roi_trilhos(formato, linhas, tipo_captura):
    espessura = ESPESSURA_ROI_DRONE if tipo_captura == "drone" else ESPESSURA_ROI_TRADICIONAL
    mascara = np.zeros(formato[:2], dtype=np.uint8)

    for linha in linhas:
        cv2.line(mascara, (linha["x1"], linha["y1"]), (linha["x2"], linha["y2"]), 255, espessura)

    return mascara


def aplicar_overlay(imagem, mascara, cor, alpha=0.35):
    saida = imagem.copy()
    camada = np.zeros_like(imagem)
    camada[:, :] = cor
    return np.where(mascara[:, :, None] > 0, cv2.addWeighted(saida, 1 - alpha, camada, alpha, 0), saida)


def detectar_linhas_trilhos(imagem, tipo_captura):
    mascara_verde = criar_mascara_verde(imagem)
    imagem_para_linhas = imagem.copy()

    if tipo_captura == "drone":
        imagem_para_linhas[mascara_verde > 0] = (35, 35, 35)

    cinza = cv2.cvtColor(imagem_para_linhas, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cinza = clahe.apply(cinza)
    cinza = cv2.GaussianBlur(cinza, (5, 5), 0)
    bordas = cv2.Canny(cinza, CANNY_BAIXO, CANNY_ALTO)

    if tipo_captura == "drone":
        bordas = cv2.bitwise_and(bordas, cv2.bitwise_not(mascara_verde))

    comprimento_minimo = HOUGH_MIN_LINE_LENGTH_DRONE if tipo_captura == "drone" else HOUGH_MIN_LINE_LENGTH_TRADICIONAL
    linhas = cv2.HoughLinesP(
        bordas,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=comprimento_minimo,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )

    linhas_brutas = []
    if linhas is not None:
        for linha in linhas:
            x1, y1, x2, y2 = linha[0]
            comprimento = float(np.hypot(x2 - x1, y2 - y1))
            if comprimento < comprimento_minimo:
                continue

            registro = {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "comprimento": comprimento,
                "angulo": calcular_angulo_linha(x1, y1, x2, y2),
            }

            if tipo_captura == "drone" and sobreposicao_linha_mascara(registro, mascara_verde) > SOBREPOSICAO_VERDE_LINHA_MAX:
                continue

            linhas_brutas.append(registro)

    linhas_brutas.sort(key=lambda linha: linha["comprimento"], reverse=True)
    limite = MAX_CANDIDATAS_DRONE if tipo_captura == "drone" else MAX_CANDIDATAS_TRADICIONAL
    candidatas = reduzir_linhas_redundantes(linhas_brutas, limite)
    orientadas = filtrar_linhas_por_orientacao(candidatas)
    orientadas.sort(key=lambda linha: linha["comprimento"], reverse=True)
    max_linhas = MAX_LINHAS_DRONE if tipo_captura == "drone" else MAX_LINHAS_TRADICIONAL
    linhas_filtradas = orientadas[:max_linhas]

    mascara_roi = criar_mascara_roi_trilhos(imagem.shape, linhas_filtradas, tipo_captura)
    debug_linhas_sem_vegetacao = desenhar_linhas(imagem_para_linhas, candidatas, cor=(0, 165, 255), espessura=1)
    debug_linhas_filtradas = desenhar_linhas(imagem, linhas_filtradas, cor=COR_CIANO, espessura=4)
    debug_roi = aplicar_overlay(debug_linhas_filtradas, mascara_roi, COR_ROSA, alpha=0.30)

    return {
        "linhas_filtradas": linhas_filtradas,
        "mascara_roi": mascara_roi,
        "mascara_verde": mascara_verde,
        "debug_bordas": bordas,
        "debug_linhas_sem_vegetacao": debug_linhas_sem_vegetacao,
        "debug_linhas_filtradas": debug_linhas_filtradas,
        "debug_roi": debug_roi,
    }


def contornos_filtrados(mascara, area_minima, limite=None):
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regioes = []

    for contorno in contornos:
        area = cv2.contourArea(contorno)
        if area < area_minima:
            continue
        x, y, w, h = cv2.boundingRect(contorno)
        if w < 18 or h < 18:
            continue
        regioes.append({"contorno": contorno, "area": area, "retangulo": (x, y, w, h)})

    regioes.sort(key=lambda regiao: regiao["area"], reverse=True)
    if limite is not None:
        regioes = regioes[:limite]
    return regioes


def detectar_vegetacao_relevante(imagem, mascara_roi, tipo_captura):
    mascara = criar_mascara_verde(imagem)
    if mascara_roi is not None and cv2.countNonZero(mascara_roi) > 0:
        mascara = cv2.bitwise_and(mascara, mascara_roi)

    area_minima = AREA_VEGETACAO_DRONE if tipo_captura == "drone" else AREA_VEGETACAO_TRADICIONAL
    regioes = contornos_filtrados(mascara, area_minima)
    mascara_filtrada = np.zeros(mascara.shape[:2], dtype=np.uint8)
    for regiao in regioes:
        cv2.drawContours(mascara_filtrada, [regiao["contorno"]], -1, 255, thickness=cv2.FILLED)

    debug = aplicar_overlay(imagem, mascara_filtrada, COR_VERDE, alpha=0.45)
    return mascara_filtrada, regioes, debug


def detectar_residuos_artificiais(imagem, mascara_roi, tipo_captura):
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    saturados = cv2.inRange(hsv[:, :, 1], 115, 255)
    muito_claros = cv2.inRange(cinza, 225, 255)
    nao_verde = cv2.bitwise_not(criar_mascara_verde(imagem))
    mascara = cv2.bitwise_or(saturados, muito_claros)
    mascara = cv2.bitwise_and(mascara, nao_verde)

    if mascara_roi is not None and cv2.countNonZero(mascara_roi) > 0:
        mascara = cv2.bitwise_and(mascara, mascara_roi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, iterations=1)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)

    area_minima = AREA_RESIDUO_DRONE if tipo_captura == "drone" else AREA_RESIDUO_TRADICIONAL
    regioes = contornos_filtrados(mascara, area_minima, limite=MAX_REGIOES_RESIDUOS)
    mascara_filtrada = np.zeros(mascara.shape[:2], dtype=np.uint8)
    for regiao in regioes:
        cv2.drawContours(mascara_filtrada, [regiao["contorno"]], -1, 255, thickness=cv2.FILLED)

    debug = aplicar_overlay(imagem, mascara_filtrada, COR_LARANJA, alpha=0.45)
    return mascara_filtrada, regioes, debug


def contar_obstrucoes_criticas(regioes_vegetacao, regioes_residuos, tipo_captura, linhas_filtradas):
    area_critica = AREA_CRITICA_DRONE if tipo_captura == "drone" else AREA_CRITICA_TRADICIONAL
    obstrucoes = 0

    for regiao in regioes_vegetacao + regioes_residuos:
        if regiao["area"] >= area_critica:
            obstrucoes += 1

    if tipo_captura == "drone" and len(linhas_filtradas) < 2 and (regioes_vegetacao or regioes_residuos):
        obstrucoes += 1

    return obstrucoes


def adicionar_legenda(imagem):
    saida = imagem.copy()
    itens = [
        ("Vegetacao", COR_VERDE),
        ("Residuo/objeto", COR_LARANJA),
        ("Regiao critica", COR_VERMELHO),
        ("Trilho provavel", COR_CIANO),
        ("Regiao de interesse", COR_ROSA),
    ]

    x0, y0 = 12, 12
    largura, altura = 290, 28 + len(itens) * 24
    overlay = saida.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + largura, y0 + altura), (255, 255, 255), -1)
    saida = cv2.addWeighted(overlay, 0.72, saida, 0.28, 0)
    cv2.rectangle(saida, (x0, y0), (x0 + largura, y0 + altura), (210, 210, 210), 1)

    y = y0 + 25
    for texto, cor in itens:
        cv2.rectangle(saida, (x0 + 12, y - 12), (x0 + 30, y + 4), cor, -1)
        cv2.putText(saida, texto, (x0 + 40, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        y += 24

    return saida


def desenhar_resultado_final(imagem, dados_linhas, regioes_vegetacao, regioes_residuos, obstrucoes_criticas):
    resultado = aplicar_overlay(imagem, dados_linhas["mascara_roi"], COR_ROSA, alpha=0.18)

    for linha in dados_linhas["linhas_filtradas"]:
        cv2.line(resultado, (linha["x1"], linha["y1"]), (linha["x2"], linha["y2"]), COR_CIANO, 4)

    for regiao in regioes_vegetacao:
        cv2.drawContours(resultado, [regiao["contorno"]], -1, COR_VERDE, 3)

    for regiao in regioes_residuos:
        x, y, w, h = regiao["retangulo"]
        cv2.rectangle(resultado, (x, y), (x + w, y + h), COR_LARANJA, 3)

    regioes_criticas = sorted(regioes_vegetacao + regioes_residuos, key=lambda regiao: regiao["area"], reverse=True)
    for regiao in regioes_criticas[:obstrucoes_criticas]:
        x, y, w, h = regiao["retangulo"]
        cv2.rectangle(resultado, (x, y), (x + w, y + h), COR_VERMELHO, 4)

    return adicionar_legenda(resultado)


def classificar_status(tipo_captura, linhas_filtradas, vegetacao_relevante, residuos_relevantes, obstrucoes_criticas):
    if tipo_captura == "tradicional":
        if vegetacao_relevante > 3 or residuos_relevantes > 4 or obstrucoes_criticas > 0:
            return "ALTO"
        if 1 <= vegetacao_relevante <= 3 or 2 <= residuos_relevantes <= 4:
            return "MEDIO"
        return "BAIXO"

    if obstrucoes_criticas > 0 or vegetacao_relevante > 4 or (linhas_filtradas < 2 and residuos_relevantes > 1):
        return "ALTO"
    if linhas_filtradas < 2 or 1 <= vegetacao_relevante <= 4 or 1 <= residuos_relevantes <= 4:
        return "MEDIO"
    return "BAIXO"


def salvar_imagem(caminho_saida, imagem):
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    sucesso = cv2.imwrite(str(caminho_saida), imagem)
    if not sucesso:
        print(f"[erro] Nao foi possivel salvar: {caminho_saida}")


def nome_base_saida(caminho_imagem, tipo_captura):
    raiz = PASTA_IMAGENS / tipo_captura
    relativo = Path(caminho_imagem).relative_to(raiz)
    nome_seguro = "_".join(relativo.with_suffix("").parts)
    for caractere in '<>:"/\\|?*':
        nome_seguro = nome_seguro.replace(caractere, "_")
    return f"{tipo_captura}_{nome_seguro}"


def processar_imagem(caminho_imagem, tipo_captura):
    imagem = carregar_imagem(caminho_imagem)
    if imagem is None:
        return None

    imagem = redimensionar_imagem(imagem, LARGURA_MAXIMA)
    dados_linhas = detectar_linhas_trilhos(imagem, tipo_captura)
    mascara_vegetacao, regioes_vegetacao, debug_vegetacao = detectar_vegetacao_relevante(
        imagem, dados_linhas["mascara_roi"], tipo_captura
    )
    _, regioes_residuos, debug_residuos = detectar_residuos_artificiais(imagem, dados_linhas["mascara_roi"], tipo_captura)
    obstrucoes_criticas = contar_obstrucoes_criticas(
        regioes_vegetacao, regioes_residuos, tipo_captura, dados_linhas["linhas_filtradas"]
    )
    resultado_final = desenhar_resultado_final(imagem, dados_linhas, regioes_vegetacao, regioes_residuos, obstrucoes_criticas)

    linhas_filtradas = len(dados_linhas["linhas_filtradas"])
    vegetacao_relevante = len(regioes_vegetacao)
    residuos_relevantes = len(regioes_residuos)
    status = classificar_status(
        tipo_captura, linhas_filtradas, vegetacao_relevante, residuos_relevantes, obstrucoes_criticas
    )

    base = nome_base_saida(caminho_imagem, tipo_captura)
    caminho_resultado = PASTA_RESULTADOS / f"{base}_resultado_final.jpg"
    caminho_debug_roi = PASTA_RESULTADOS / f"{base}_debug_roi_trilhos.jpg"
    caminho_debug_vegetacao = PASTA_RESULTADOS / f"{base}_debug_vegetacao.jpg"
    caminho_debug_residuos = PASTA_RESULTADOS / f"{base}_debug_residuos.jpg"

    salvar_imagem(PASTA_RESULTADOS / f"{base}_original.jpg", imagem)
    salvar_imagem(PASTA_RESULTADOS / f"{base}_linhas_trilhos.jpg", dados_linhas["debug_linhas_filtradas"])
    salvar_imagem(PASTA_RESULTADOS / f"{base}_vegetacao.jpg", debug_vegetacao)
    salvar_imagem(PASTA_RESULTADOS / f"{base}_regioes_suspeitas.jpg", resultado_final)
    salvar_imagem(caminho_resultado, resultado_final)
    salvar_imagem(caminho_debug_roi, dados_linhas["debug_roi"])
    salvar_imagem(caminho_debug_vegetacao, debug_vegetacao)
    salvar_imagem(caminho_debug_residuos, debug_residuos)

    if tipo_captura == "drone":
        salvar_imagem(PASTA_RESULTADOS / f"{base}_debug_mascara_vegetacao.jpg", dados_linhas["mascara_verde"])
        salvar_imagem(PASTA_RESULTADOS / f"{base}_debug_linhas_sem_vegetacao.jpg", dados_linhas["debug_linhas_sem_vegetacao"])
        salvar_imagem(PASTA_RESULTADOS / f"{base}_debug_linhas_filtradas.jpg", dados_linhas["debug_linhas_filtradas"])
        salvar_imagem(PASTA_RESULTADOS / f"{base}_debug_roi_estreita.jpg", dados_linhas["debug_roi"])
    else:
        salvar_imagem(PASTA_RESULTADOS / f"{base}_debug_linhas_filtradas.jpg", dados_linhas["debug_linhas_filtradas"])

    print(f"Imagem: {Path(caminho_imagem).name}")
    print(f"Tipo: {tipo_captura}")
    print(f"Linhas filtradas: {linhas_filtradas}")
    print(f"Vegetacao relevante: {vegetacao_relevante}")
    print(f"Residuos relevantes: {residuos_relevantes}")
    print(f"Obstrucoes criticas: {obstrucoes_criticas}")
    print(f"Status preliminar: {status}")
    print("-" * 50)

    return {
        "nome_arquivo": Path(caminho_imagem).name,
        "tipo_captura": tipo_captura,
        "linhas_filtradas": linhas_filtradas,
        "vegetacao_relevante": vegetacao_relevante,
        "residuos_relevantes": residuos_relevantes,
        "obstrucoes_criticas": obstrucoes_criticas,
        "status_preliminar": status,
        "caminho_resultado_final": str(caminho_resultado),
        "caminho_debug_roi": str(caminho_debug_roi),
        "caminho_debug_vegetacao": str(caminho_debug_vegetacao),
        "caminho_debug_residuos": str(caminho_debug_residuos),
    }


def listar_imagens(pasta):
    if not pasta.exists():
        return []
    return sorted(
        caminho
        for caminho in pasta.rglob("*")
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM
    )


def salvar_relatorio_csv(resultados):
    campos = [
        "nome_arquivo",
        "tipo_captura",
        "linhas_filtradas",
        "vegetacao_relevante",
        "residuos_relevantes",
        "obstrucoes_criticas",
        "status_preliminar",
        "caminho_resultado_final",
        "caminho_debug_roi",
        "caminho_debug_vegetacao",
        "caminho_debug_residuos",
    ]
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with CAMINHO_CSV.open("w", newline="", encoding="utf-8") as arquivo_csv:
        escritor = csv.DictWriter(arquivo_csv, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resultados)


def processar_pasta():
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    resultados = []

    for tipo_captura in ("tradicional", "drone"):
        pasta = PASTA_IMAGENS / tipo_captura
        imagens = listar_imagens(pasta)

        if not imagens:
            print(f"[aviso] Nenhuma imagem encontrada em: {pasta}")
            continue

        print(f"Processando {len(imagens)} imagem(ns) em {pasta}...")
        for caminho_imagem in imagens:
            resultado = processar_imagem(caminho_imagem, tipo_captura)
            if resultado is not None:
                resultados.append(resultado)

    salvar_relatorio_csv(resultados)
    print(f"Processamento concluido. Imagens processadas: {len(resultados)}")
    print(f"Resultados salvos em: {PASTA_RESULTADOS.resolve()}")
    print(f"Relatorio CSV: {CAMINHO_CSV.resolve()}")
    return resultados


if __name__ == "__main__":
    processar_pasta()
