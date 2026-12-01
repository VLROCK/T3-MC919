# Matching V3: painéis/texto aprendidos e geometria sem veto neural

Implementação independente inspirada na solução de **shiba-inu, 2º no privado**
da competição. O objetivo é testar os componentes que faltavam ao nosso método,
não apresentar uma reprodução da pontuação publicada. V1/V2 e seus caches ficam
preservados. LeJEPA não participa desta rodada: nosso teste de pares reais ainda
não mostrou ganho convincente para justificar outro treinamento de representação.

## Desenho do experimento

1. Congelar os mesmos CSVs 70/15/15. Gerar dados dos detectores usando apenas as
   **1.665 imagens autênticas do treino canônico**, sem consultar máscaras de
   falsificação. Uma separação interna de 90/10 por `group_id` impede que uma
   imagem doadora apareça no treino e na validação sintética dos detectores.
2. Treinar **YOLOv8s** para `content/graph` e **YOLOv8n** para texto, inicializados
   nos pesos COCO genéricos públicos. Os modelos da solução vencedora não são
   usados: o enunciado proíbe pesos de terceiros treinados nesta competição.
3. Inferir painéis, gráficos e texto na resolução original. Excluir gráficos e
   texto do matching. Se não houver painel detectado, usar a imagem inteira,
   ainda excluindo gráficos/texto detectados; registrar esse fallback.
4. Extrair SIFT sensível e fazer matching G2NN com FLANN. Ajustar similaridades
   com RANSAC global e local, incluindo reflexão, e separar grupos espaciais.
5. Consolidar fragmentos em duas etapas; produzir uma instância com as duas
   regiões relacionadas. Refinar os convex hulls com a transformação e sua
   inversa. **Nenhuma probabilidade CNN/ViT veta uma correspondência geométrica.**
6. Avaliar seis ablações fixas na validação e escolher pelo S oficial.
   Supplemental e controles negativos são diagnósticos separados; não escolhem
   configuração, pesos, limiares ou época. O teste canônico não é avaliado.

## Dados e treinamento dos detectores

Não há anotações manuais de painéis/texto neste projeto. Esta é uma limitação
concreta: os rótulos abaixo não equivalem às anotações da solução de referência.

| Componente | Dados próprios | Modelo e parâmetros |
|---|---|---|
| Painéis | 1.200 composições de treino + 160 de validação interna; grades de 1–3 linhas/colunas, recortes por separadores do treino autêntico e gráficos procedurais | YOLOv8s; 20 épocas; batch 8; 640 px |
| Texto | 1.600 composições de treino + 200 de validação interna; pseudo-rótulos DBNet ICDAR15 e texto sintético com caixas exatas | YOLOv8n; 15 épocas; batch 8; 640 px |
| Ambos | Doadores separados por grupo entre treino/validação internos | AdamW, lr 1e-3, lr final planejado 1e-4, weight decay 5e-4; patience 5; seed 42; orçamento de 1,6 h verificado ao fim de cada época |

Os painéis extraídos são **rótulos fracos de conteúdo/layout**: podem conter texto
ou gráficos residuais. A classe `content` não certifica origem biológica. DBNet
pode confundir estruturas com letras e não recebe correção humana. A validação
sintética mede os próprios rótulos fracos, não a qualidade real de painel/texto
em figuras inéditas. Galerias e ablações devem orientar a decisão sobre anotação
manual posterior, sem usar o diagnóstico supplemental para seleção automática.

Aumentações YOLO: deslocamento ±5%, escala ±20%, mosaic 0,2 (desativado nas três
últimas épocas), variações HSV pequenas; flip horizontal 0,5 somente para painéis.
Sem flip para texto, mixup ou rotação geométrica. Texto sintético varia conteúdo,
posição, tamanho 10–30 e fundo; esta versão usa uma fonte, sem ensemble.
`amp=False` evita o teste AMP da biblioteca baixar outro modelo nos nós offline.
O warmup dura uma época e começa com LR de bias zero, evitando o valor padrão
0,1 da biblioteca, que seria alto em relação ao nosso AdamW de 1e-3.

Inferência: confiança de conteúdo 0,25; gráficos 0,60 (mais conservador por serem
rótulos fracos que excluem regiões); texto 0,30 em 640/1280, união de caixas,
padding de 1 pixel original. Boxes são reprojetadas pelo YOLO e verificadas nos
limites da imagem. Grayscale/aspecto e periodicidade são **proxies explícitos**
para variar o suporte geométrico, não classificadores de Western blot/milho.

## Geometria e justificativas

| Etapa | Escolha fixa nesta rodada | Motivação e limite |
|---|---|---|
| SIFT | contraste 0,001; ampliar 4× quando maior lado <1.024; teto 4.096 px/12 MP/24 mil pontos | Recuperar textura fraca, seguindo a experiência do 2º colocado; limites adaptados ao cluster compartilhado |
| G2NN | α=0,7; 48 vizinhos; FLANN 4 árvores/96 checks; até 32 mil arestas | Aceitar múltiplos candidatos semelhantes antes de uma quebra de distância, em vez de exigir um único vizinho |
| Separação | max(8 px, 1% do maior lado) | Evitar auto-correspondências locais triviais |
| RANSAC | similaridade ±reflexão; erro 2 px originais; 3.000 iterações; confiança 0,995; escala 0,25–4 | Excluir deformações sem interpretação de copy-move rígido; não cobre deformação não rígida |
| Suporte | 12 inliers; 8 para faixa cinza alongada; 30 para proxy de repetição; razão mínima 0,20 | Mais tolerância em estruturas esparsas e maior rigor em periodicidade; são hipóteses a ablar, não valores ótimos demonstrados |
| Busca | até 3 modelos globais + 20 tentativas locais, usando painéis e densidade; HDBSCAN min cluster 4/min samples 3 | Recuperar operações pequenas e separar regiões espacialmente distintas; teto de 32 registros |
| Merge | erro relativo da transformação ≤0,02 e distância ≤0,2 diagonal; depois IoMin ≥0,3 entre caixas de extremidades | Evitar contar fragmentos como cópias independentes; união transitiva ainda pode agrupar operações distintas |
| Máscara | hull + dilatação 0,1√área, limitada a 3–32 px; suporte bidirecional com tolerância média+2σ | Preservar fonte e destino, removendo regiões geometricamente incompatíveis; hull pode incluir fundo |

SIFT e matching para copy-move têm base em [Lowe, IJCV 2004](https://www.cs.ubc.ca/~lowe/keypoints/)
e [Amerini et al., TIFS 2011](https://flore.unifi.it/handle/2158/406010).
O agrupamento segue a família [HDBSCAN](https://arxiv.org/abs/1705.07321).
A escolha concreta de YOLO + SIFT sensível, busca local/global e consolidação vem
do [relato e código públicos do segundo colocado](https://github.com/oshima-yoppi/luc_pub/blob/main/docs/README.md),
não de uma garantia acadêmica para estes hiperparâmetros. YOLO usa a versão
[Ultralytics 8.3.231](https://github.com/ultralytics/ultralytics/tree/v8.3.231).

Diferenças importantes da referência: um modelo por tarefa em vez de cinco YOLOv8m;
sem BioFors ou anotações manuais adicionais; classes/proxies diferentes; limites
de pontos, modelos e computação; RANSAC de similaridade e HDBSCAN do scikit-learn.
G2NN usa a distância do primeiro vizinho elegível como âncora. O código de
referência usa um teste ancorado, enquanto sua fórmula textual é ambígua; aqui
vizinhos espacialmente próximos são removidos antes da escolha da âncora.
O refinamento bidirecional é uma implementação própria da ideia descrita,
com tolerância de reprojeção realmente aplicada, sem copiar o programa original.

## Executar no cluster

No nó de login/headnode, dentro do clone já configurado:

```bash
cd ~/T3-MC919
git pull --ff-only
source .venv/bin/activate
bash scripts/setup_matching_v3.sh
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v3.sh
```

Se necessário, informe `DATA_ROOT=/caminho/da/pasta` que contém `train_images/`,
`train_masks/`, `supplemental_images/` e `supplemental_masks/`.
O setup preserva PyTorch/CUDA, NumPy e OpenCV já instalados. Instala o YOLO sem
resolver novamente esses pacotes; faz prefetch de ~29 MB de pesos COCO + fonte e
reutiliza o DBNet (~49 MB). Pesos e fonte têm SHA256 e tamanho fixos.

O headnode apresentou `Illegal instruction` ao importar o runtime padrão do
Polars: sua CPU não expõe AVX2 e outras instruções exigidas pelo binário. O setup
agora instala `polars[rtcompat]==1.44.2`, conforme a
[orientação oficial para CPUs antigas](https://docs.pola.rs/user-guide/installation/#legacy-cpu).
O runtime compatível é selecionado no setup e nos jobs; o preflight verifica
versões e uma pequena operação antes da submissão. Os pacotes runtime padrão e
compatível podem coexistir. A correção não requer refazer downloads de pesos nem
alterar CUDA. Não use `POLARS_SKIP_CPU_CHECK` para contornar essa incompatibilidade.

A cadeia é serial: preparo CPU → painel GPU → texto GPU → layouts GPU →
matching CPU (7 shards, concorrência **1**) → análise CPU/coleta. Cada job usa
4 CPUs/16 GiB; somente os três estágios GPU pedem uma GPU. Não usa nós exclusivos.
Painel/texto têm limite SLURM de 2 h cada; etapas CPU, 4 h por job. São limites,
não previsão de duração; filas aumentam o tempo de parede. Dados sintéticos,
pesos e geometria ficam em `outputs/matching_v3/`, fora do Git.

```bash
squeue -u "$USER"
# Depois, use os IDs impressos pelo submit:
sacct -j ID_PREP,ID_PANEL,ID_TEXT,ID_LAYOUTS,ID_MATCH,ID_ANALYZE \
  --format=JobID,JobName,State,Elapsed,ExitCode --noheader
```

Se algum job falhar, preserve o log correspondente em `logs/t3-v3-*.out`.
Layouts e shards retomam registros íntegros. O preparo incompleto é regenerado
deterministicamente. Treino incompleto não é sobrescrito automaticamente: envie
o log antes de gastar outra alocação. Para um experimento diferente, use
`V3_OUT=outputs/matching_v3_r2 V3_REPORTS=results/matching_v3_r2`; código,
ambiente e configuração precisam permanecer iguais durante uma execução.

## Saídas para análise

`reports/summary.csv/json`: S oficial, accuracy, precision, recall, F1 de imagem,
FPR em autênticas, oF1 em falsas detectadas/todas as falsas, Dice da união e número
de detecções sem sobreposição. FPR é nulo quando não há autênticas.
`*_per_image.csv`: grupo, instâncias GT/preditas e áreas; `gallery/`: GT/predição.
`matching_diagnostics.csv` e `runtime.json`: tempos, limites atingidos, fração de
painéis vazios e área permitida. `comparison_previous.csv` traz o estudo anterior
apenas se seu manifesto de validação corresponder exatamente.

Ablações: `main`, `no_panels` (sem exclusão de gráficos/painéis), `no_text`,
`global_only`, `no_merge`, `hull_only`. As duas primeiras ablações de layout
refazem correspondências; as de pós-processamento reutilizam a geometria.
São seis configurações fixas, sem varredura de dezenas de limiares. O bootstrap
pareado por grupo é descritivo, pois reutiliza a validação na seleção.

O supplemental é composto de falsas: comparar seu S diretamente com o S de uma
validação mista confunde distribuição de classes com localização. Compare
`oF1_all_forged` entre os dois conjuntos. O pequeno controle negativo tampouco
estima com precisão a taxa de falsos positivos da população.

A coleta automática copia apenas relatórios, proveniência e curvas dos detectores
para `results/matching_v3/`. Se precisar refazê-la:

```bash
.venv/bin/python scripts/collect_v3_results.py
git add results/matching_v3
git commit -m "Resultados matching V3"
git push
```

Inferência sem rótulos no ambiente do projeto está disponível em
`scripts/predict_v3.py` (`--experiment`, `--images`, `--sample-submission`,
`--output`, `--device`). Valida IDs dinâmicos e hashes dos dois modelos.
Não submete ao Kaggle nem abre o teste local automaticamente. O pacote portátil
de Kaggle deve ser congelado depois de examinar qualidade e tempos desta rodada.

## Verificação local

Os testes cobrem reflexões, escala, G2NN/auto-correspondências, duas extremidades,
consolidação de instâncias, separação de doadores, caches retomáveis, rejeição de
alterações, métrica oficial e cadeia SLURM simulada. O teste integrado usa uma
imagem sintética com cópia e uma autêntica; não é estimativa de desempenho.
Foram aprovados 342 testes, incluindo a simulação do scheduler. Também foi
executado um treino real de uma época de cada YOLO em CPU com uma fixture pequena,
seguido de inferência nativa. Ambiente e escopo estão em
`docs/matching_v3_validation.json`; o treinamento completo em GPU cabe ao cluster.
