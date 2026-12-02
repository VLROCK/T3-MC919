# Relatório final — MC919 / Trabalho 3

O arquivo de entrega é `relatorio.pdf`, compilado de `relatorio.tex`. São **10 páginas totais: capa, sumário, seis páginas de conteúdo, uma página de referências e uma de anexo**. O texto está em português; o documento Horus fornecido pelo grupo foi usado como referência de organização e tom, sem copiar seu conteúdo.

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
- `imagens/`: galerias do dataset, distribuições, diagrama vetorial, exemplo de acerto/falso positivo e captura Kaggle.
- `tabelas/`: resultados dos baselines, evolução, ablações e leaderboard.
- `dados/submissao_final.json`: escores informados na captura, link do notebook, identificação dos pesos e perfil de execução de 32 imagens do ZIP exportado.
- `dados/fontes_pipeline.json`: hashes dos relatórios utilizados na atualização final.
- `dados/experimentos_auxiliares.json`: snapshots das métricas V1/V2 e do proxy LeJEPA, com hashes das fontes originais.
- `dados/exemplos_visuais.json`: identificadores e hashes da curadoria exploratória.

O novo gerador usa somente relatórios existentes:

```bash
python relatorio/gerar_pipeline.py
```

Para recriar também a figura de acerto/erro, forneça o dataset já extraído:

```bash
python relatorio/gerar_pipeline.py --data-root data/recodai-luc-scientific-image-forgery-detection
```

Os geradores anteriores `gerar_figuras.py` e `gerar_exemplos.py` preservam a reprodução das figuras exploratórias e dos baselines iniciais. Estes usam os arquivos originais em `outputs/` e o dataset local. Nenhum gerador treina ou executa inferência.

## Escopo dos números

Os resultados locais dos modelos são das **766 imagens de validação**, que participaram das escolhas de arquitetura e parâmetros. O supplemental contém 44 forjadas e foi consultado como diagnóstico; não é um teste independente e não mede falsos positivos em autênticas.

O teste local reservado de 768 imagens **não foi executado**. Sua composição permite calcular o baseline sempre autêntico, 357/768, mas não o desempenho do pipeline. Essa limitação aparece explicitamente no relatório. Não foram realizados novos treinos ou testes para completar o texto.

O notebook da submissão final é:
https://www.kaggle.com/code/laika78/notebook6e2f88cefc?scriptVersionId=376878143

A pontuação privada corresponderia ao **6º lugar na classificação final**, conforme informação fornecida pelo grupo. Os valores de 0,304 para o baseline Kaggle e 0,551 para o primeiro colocado são referências do enunciado; não foram obtidos por submissões adicionais do grupo. O tempo de 87,8 s é do pacote em 32 imagens no cluster, incluindo inicialização, e não do teste oculto completo.

Os exemplos exploratórios usam GT; a figura de análise de erros distingue GT, predição e falsa acusação. Componentes desconectados podem pertencer à mesma instância. Modalidades e causas da diferença de domínio são interpretações, não metadados certificados ou conclusões causais.
