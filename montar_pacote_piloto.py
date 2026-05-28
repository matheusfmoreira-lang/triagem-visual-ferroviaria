from pathlib import Path
import shutil
import zipfile


PASTA_PACOTE = Path("pacote_piloto_dnit")
PASTA_RELATORIO = PASTA_PACOTE / "01_relatorio_tecnico"
PASTA_VISUAIS = PASTA_PACOTE / "02_resultados_visuais"
PASTA_CODIGO = PASTA_PACOTE / "03_codigo_fonte"
PASTA_CSV = PASTA_PACOTE / "04_csv_resultados"
PASTA_MELHORES = Path("resultados_separados") / "melhores_exemplos"
PASTA_SEPARADOS = Path("resultados_separados")
PASTA_RESULTADOS = Path("resultados")
ARQUIVO_ZIP = Path("pacote_piloto_dnit.zip")


README_CONTEUDO = """Protótipo de Visão Computacional para Triagem Visual de Trechos Ferroviários Urbanos

Descrição:
Este projeto é um protótipo exploratório de visão computacional aplicado à análise de imagens ferroviárias urbanas. O sistema processa imagens obtidas por levantamento tradicional e drone, buscando destacar regiões visualmente suspeitas relacionadas à presença de vegetação, resíduos, obstruções e baixa visibilidade da via.

Objetivo:
Avaliar a viabilidade de uso de técnicas de visão computacional para apoiar a triagem visual de trechos ferroviários.

Abordagem:
- Processamento de imagens com Python e OpenCV
- Detecção de linhas prováveis dos trilhos
- Criação de região de interesse ao redor da via
- Segmentação de vegetação
- Identificação preliminar de resíduos e obstruções
- Classificação preliminar em BAIXO, MÉDIO e ALTO

Resultados preliminares:
- Imagens tradicionais apresentaram maior potencial para análise de detalhes próximos aos trilhos
- Imagens de drone apresentaram maior potencial para análise contextual e continuidade visual da via
- O método ainda precisa de validação técnica e refinamento com banco de dados anotado

Importante:
Este sistema é um protótipo em desenvolvimento. Ele não substitui inspeção técnica ferroviária. Os resultados devem ser utilizados apenas como apoio à triagem visual e priorização de análises futuras.

Autor:
Matheus Felix Moreira
"""


RELATORIO_CONTEUDO = """# Relatório Técnico Piloto — Protótipo de Visão Computacional para Triagem Visual de Trechos Ferroviários Urbanos

## 1. Contextualização

O Protótipo de Visão Computacional para Triagem Visual de Trechos Ferroviários Urbanos foi desenvolvido como um protótipo exploratório de visão computacional aplicado à análise visual de trechos ferroviários urbanos. A proposta parte da necessidade de organizar e interpretar imagens obtidas por levantamento tradicional e por drone, buscando apoiar a triagem inicial de pontos que possam demandar avaliação técnica posterior.

## 2. Objetivo

O objetivo deste piloto é avaliar a viabilidade do uso de técnicas de processamento de imagens para identificar, de forma preliminar, regiões visualmente suspeitas associadas à presença de vegetação, resíduos, obstruções e baixa visibilidade da via ferroviária.

## 3. Materiais analisados

Foram analisadas imagens capturadas em dois modos principais: registros tradicionais próximos aos trilhos e imagens aéreas obtidas por drone. As imagens tradicionais favorecem a observação de detalhes locais, como resíduos, vegetação próxima e elementos junto ao lastro. As imagens de drone favorecem a leitura contextual do trecho, a continuidade visual da via e a relação da ferrovia com o entorno urbano.

## 4. Metodologia inicial

A metodologia utiliza Python e OpenCV para carregar imagens, reduzir dimensões quando necessário, detectar linhas prováveis dos trilhos, criar regiões de interesse, segmentar vegetação e identificar possíveis resíduos ou obstruções. O processamento foi separado por tipo de captura, pois imagens tradicionais e imagens de drone apresentam escalas, perspectivas e fontes de ruído diferentes.

No modo tradicional, o foco está em vegetação relevante, resíduos artificiais e obstruções próximas à via. No modo drone, o foco está na localização geral da via, continuidade visual dos trilhos e grandes interferências dentro da região de interesse, evitando classificar vegetação lateral como falha.

## 5. Diferença entre segmentação e detecção

Segmentação é o processo de separar regiões da imagem com características semelhantes, como áreas verdes associadas à vegetação ou áreas claras associadas a possíveis resíduos. Detecção é o processo de localizar elementos ou ocorrências específicas, como linhas prováveis dos trilhos ou regiões classificadas como suspeitas.

Neste protótipo, a segmentação auxilia a construir máscaras visuais, enquanto a detecção organiza essas informações em regiões de interesse e contagens preliminares.

## 6. Resultados preliminares

Os resultados indicam que as imagens tradicionais são mais adequadas para análise de detalhes próximos aos trilhos, enquanto as imagens de drone são úteis para análise contextual e avaliação visual da continuidade da via. A criação de regiões de interesse reduziu marcações fora da faixa provável dos trilhos. A separação entre modos tradicional e drone também reduziu falsos positivos associados a árvores, sombras, lastro e texturas urbanas.

## 7. Limitações

O protótipo não realiza diagnóstico estrutural e não possui validação com base anotada por especialistas. A detecção ainda pode variar conforme iluminação, perspectiva, resolução, presença de sombras, tipo de pavimento e condição visual dos trilhos. O método também não diferencia, de forma definitiva, todos os tipos de resíduos, vegetação ou obstruções.

## 8. Próximas etapas

As próximas etapas recomendadas incluem criação de banco de imagens anotado, validação com especialistas ferroviários, ajuste dos parâmetros por classe de imagem, comparação com métodos de aprendizado de máquina e definição de métricas objetivas de desempenho, como precisão, revocação e taxa de falsos positivos.

## 9. Observação final

Este sistema identifica regiões visualmente suspeitas para apoio à triagem. Não substitui inspeção técnica ferroviária. Os resultados devem ser interpretados como apoio exploratório para priorização de análises futuras.
"""


def criar_pastas():
    for pasta in (PASTA_RELATORIO, PASTA_VISUAIS, PASTA_CODIGO, PASTA_CSV):
        pasta.mkdir(parents=True, exist_ok=True)


def limpar_pasta_pacote():
    if PASTA_PACOTE.exists():
        shutil.rmtree(PASTA_PACOTE)
    if ARQUIVO_ZIP.exists():
        ARQUIVO_ZIP.unlink()


def copiar_arquivo(origem, destino):
    origem = Path(origem)
    if not origem.exists():
        return False
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(origem, destino)
    return True


def copiar_arvore(origem, destino):
    origem = Path(origem)
    if not origem.exists():
        return 0

    copiados = 0
    for arquivo in origem.rglob("*"):
        if arquivo.is_file():
            relativo = arquivo.relative_to(origem)
            if copiar_arquivo(arquivo, destino / relativo):
                copiados += 1
    return copiados


def copiar_resultados_visuais():
    copiados = 0
    copiados += copiar_arvore(PASTA_MELHORES, PASTA_VISUAIS / "melhores_exemplos")

    for tipo in ("tradicional", "drone"):
        destino_tipo = PASTA_VISUAIS / tipo
        selecionados = []
        for status in ("BAIXO", "MEDIO", "ALTO"):
            pasta = PASTA_SEPARADOS / status / tipo
            if pasta.exists():
                selecionados.extend(sorted(pasta.glob("*resultado_final*"))[:3])

        for arquivo in selecionados[:12]:
            if copiar_arquivo(arquivo, destino_tipo / arquivo.name):
                copiados += 1

    return copiados


def copiar_codigo_fonte():
    arquivos = ["processar_trilhos.py", "separar_resultados.py", "requirements.txt"]
    return sum(1 for arquivo in arquivos if copiar_arquivo(arquivo, PASTA_CODIGO / arquivo))


def copiar_csv_resultados():
    arquivos = [
        PASTA_RESULTADOS / "relatorio_processamento.csv",
        PASTA_SEPARADOS / "resumo_separacao.txt",
    ]
    copiados = sum(1 for arquivo in arquivos if copiar_arquivo(arquivo, PASTA_CSV / arquivo.name))

    for arquivo in PASTA_RESULTADOS.glob("*resumo*"):
        if arquivo.is_file() and copiar_arquivo(arquivo, PASTA_CSV / arquivo.name):
            copiados += 1

    return copiados


def criar_textos():
    (PASTA_PACOTE / "README_PROJETO.txt").write_text(README_CONTEUDO, encoding="utf-8")
    (PASTA_RELATORIO / "relatorio_tecnico_piloto.md").write_text(RELATORIO_CONTEUDO, encoding="utf-8")


def criar_zip():
    with zipfile.ZipFile(ARQUIVO_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for arquivo in PASTA_PACOTE.rglob("*"):
            if arquivo.is_file():
                zipf.write(arquivo, arquivo.relative_to(PASTA_PACOTE.parent))


def montar_pacote():
    limpar_pasta_pacote()
    criar_pastas()
    criar_textos()

    visuais = copiar_resultados_visuais()
    codigos = copiar_codigo_fonte()
    csvs = copiar_csv_resultados()
    criar_zip()

    resumo = [
        "Pacote piloto DNIT criado com sucesso.",
        f"Pasta: {PASTA_PACOTE.resolve()}",
        f"ZIP: {ARQUIVO_ZIP.resolve()}",
        f"Arquivos visuais copiados: {visuais}",
        f"Arquivos de codigo copiados: {codigos}",
        f"Arquivos CSV/resumo copiados: {csvs}",
    ]

    print("\n".join(resumo))


if __name__ == "__main__":
    montar_pacote()
