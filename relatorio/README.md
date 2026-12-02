# Relatório final — MC919 / Trabalho 3

O arquivo de entrega é `relatorio.pdf`, compilado de `relatorio.tex`. São **13 páginas totais: capa, sumário, seis páginas de conteúdo, uma página de referências e quatro de anexos**. As três últimas páginas formam o anexo B — Extras. O corpo de seis páginas foi preservado. O texto está em português; o documento Horus fornecido pelo grupo foi usado como referência de organização e tom, sem copiar seu conteúdo.

A capa traz os quatro nomes completos e o repositório. O corpo inclui análise exploratória resumida, baselines, evolução V1–V3.1, investigação de paridade, arquitetura, treinamento, parâmetros, ablações, exemplos de acerto/erro e a submissão final. As pontuações finais são **0,34710 público / 0,33710 privado**.

## Compilação

Com uma distribuição LaTeX instalada:

```bash
python relatorio/compilar.py
```

O script prefere pdfLaTeX, depois latexmk e Tectonic. Para escolher explicitamente:

```bash
python relatorio/compilar.py --engine pdflatex
```

Não é necessário BibTeX: as referências usam `thebibliography`. As imagens e tabelas já acompanham os fontes. A compilação não precisa do dataset, do ambiente de treino ou do cluster. No Overleaf, envie os arquivos e selecione `relatorio.tex` como principal. O Tectonic pode precisar baixar seu bundle na primeira execução.

As entradas antigas `relatorio_compacto.tex` e `conteudo_compacto.tex` foram mantidas por compatibilidade e agora utilizam o mesmo conteúdo final. O script atualiza também o PDF de compatibilidade; ele não é outra versão científica do trabalho.

## Fontes e figuras

- `conteudo_completo.tex`: seis páginas do corpo.
- `analise_visual.tex`: inspeção qualitativa resumida.
- `capa.tex`, `indice.tex`, `referencias.tex` e `anexo.tex`: partes complementares.
- `extras.tex`: anexo com ativações, curvas, tabela de robustez, exemplo degradado e mapa dos escores por imagem.
- `imagens/`: galerias do dataset, distribuições, diagrama vetorial, exemplo de acerto/falso positivo e captura Kaggle.
- `tabelas/`: resultados dos baselines, evolução, ablações e leaderboard.
- `dados/submissao_final.json`: escores informados na captura, link do notebook, identificação dos pesos e perfil de execução de 32 imagens do ZIP exportado.
- `dados/fontes_pipeline.json`: hashes dos relatórios utilizados na atualização final.
- `dados/experimentos_auxiliares.json`: snapshots das métricas V1/V2 e do proxy LeJEPA, com hashes das fontes originais.
- `dados/exemplos_visuais.json`: identificadores e hashes da curadoria exploratória.
- `dados/extras_analise.json`: auditoria dos 37 artefatos coletados, vínculo com os modelos submetidos, conferência da seleção e dos cálculos dos extras.
- `dados/extras_resumo.csv` e `dados/extras_por_imagem.csv`: snapshots das métricas dos extras.

O novo gerador usa somente relatórios existentes:

```bash
python relatorio/gerar_pipeline.py
```

Para recriar também a figura de acerto/erro, forneça o dataset já extraído:

```bash
python relatorio/gerar_pipeline.py --data-root data/recodai-luc-scientific-image-forgery-detection
```

Os geradores anteriores `gerar_figuras.py` e `gerar_exemplos.py` preservam a reprodução das figuras exploratórias e dos baselines iniciais. Estes usam os arquivos originais em `outputs/` e o dataset local. Nenhum gerador treina ou executa inferência.

Para auditar novamente os extras e recompor suas quatro figuras e tabela:

```bash
python relatorio/gerar_extras.py
```

Esse gerador usa `results/extras_v1/`, a seleção V3.1 e `splits/val.csv`; não precisa dos pesos nem das imagens do dataset. Requer numpy, pandas, matplotlib e PyMuPDF. Os painéis qualitativos são recortados dos PDFs já coletados, preservando seus contornos, e recebem rótulos maiores. A compilação LaTeX usa somente os arquivos prontos de `imagens/` e `tabelas/`.

## Escopo dos números

Os resultados locais dos modelos são das **766 imagens de validação**, que participaram das escolhas de arquitetura e parâmetros. O supplemental contém 44 forjadas e foi consultado como diagnóstico; não é um teste independente e não mede falsos positivos em autênticas.

O teste local reservado de 768 imagens **não foi executado**. Sua composição permite calcular o baseline sempre autêntico, 357/768, mas não o desempenho do pipeline. Essa limitação aparece explicitamente no relatório. Não foram realizados novos treinos ou testes para completar o texto.

O notebook da submissão final é:
https://www.kaggle.com/code/laika78/notebook6e2f88cefc?scriptVersionId=376878143

A pontuação privada corresponderia ao **6º lugar na classificação final**, conforme informação fornecida pelo grupo. Os valores de 0,304 para o baseline Kaggle e 0,551 para o primeiro colocado são referências do enunciado; não foram obtidos por submissões adicionais do grupo. O tempo de 87,8 s é do pacote em 32 imagens no cluster, incluindo inicialização, e não do teste oculto completo.

Os exemplos exploratórios usam GT; a figura de análise de erros distingue GT, predição e falsa acusação. Componentes desconectados podem pertencer à mesma instância. Modalidades e causas da diferença de domínio são interpretações, não metadados certificados ou conclusões causais.

## Extras incorporados em 2 de dezembro de 2026

A coleta `results/extras_v1/` terminou completa em **32 min 40 s**, com uma RTX A5000 e quatro CPUs. São **32 imagens da validação, balanceadas entre as classes, 31 grupos, dez condições e 320 inferências**, além de oito conjuntos de mapas de ativação. Não houve novo treinamento ou ajuste de limiares. O teste reservado continuou fechado.

O escore original dessa amostra foi **0,7653**; com JPEG Q50, **0,5734**; com redução a 25% seguida de recomposição, **0,5000**; com ruído σ=20, **0,5229**. As forjadas detectadas caíram de 10/16 para 4/16, 2/16 e 1/16, respectivamente. A redução a 25% produziu uma falsa acusação; nas demais condições, nenhuma. O baseline sempre autêntico dessa amostra é **0,5**, e não o da validação completa.

Os mapas Eigen-CAM dos YOLOs descrevem características de painéis e texto. O Grad-CAM pertence à CNN baseline e não ao detector V3.1 final. O GT não define os alvos dos mapas; serve à inspeção visual. A galeria do anexo mostra quatro dos oito casos, incluindo um falso negativo. Os demais permanecem em `results/extras_v1/maps/figures/`.

A auditoria confere hashes, partição, seleção fixa, modelos, médias dos escores individuais, matrizes de confusão e intervalos pareados por grupo. O único hash que exige normalização CRLF→LF é o log do job no checkout Windows. O cache das máscaras não veio na coleta; por isso, não se afirma uma repetição independente do cálculo da métrica a partir das máscaras. Os resultados são exploratórios de validação e não substituem os escores da validação completa ou do Kaggle.
