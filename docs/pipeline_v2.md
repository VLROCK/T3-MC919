# Pipeline V2: painéis nativos, verificação e ablações

A v2 é um experimento de desenvolvimento. O S=0,6087 da validação da v1 não se sustentou no Kaggle (público0,19079, privado0,13528). Não há promessa de que a v2 supere esses números. O teste local reservado permanece fechado até a decisão final.

## Evidência e mudanças

Na investigação inicial, os 44 suplementares sem sobreposição continham79 instâncias. O SIFT anterior previu183 e obteve oF1 médio0,20155; o RootSIFT da v1 previu300 e obteve0,18493. Como todos os44 são falsificados, esses valores não estimam falsos positivos em autênticas e não são diretamente comparáveis ao S da validação mista.

O primeiro piloto da v2 **com heurística de texto**, em16 suplementares escolhidos antes da execução por SHA, também foi negativo: oF1=0,20265 contra0,26541 do RootSIFTv1 e0,27604 do SIFT nos mesmos exemplos;133 previsões para33 instâncias GT. Em8 controles autênticos, FP2/8, igual ao RootSIFTv1. A inspeção mostrou eixos, nomes de genes e legendas legítimos dominando as correspondências. Essas medições ficam em `outputs/v2_engineering_pilot/`; não são resultado do detector de texto aprendido nem do híbrido com os checkpoints reais.

No piloto pareado com DBNet e parâmetros oficiais fixos, oF1 passou para0,23945 e as previsões caíram para76; FP1/8. Ainda ficou abaixo dos dois baselines anteriores nos mesmos16 casos, e97,7% do ganho sobre a heurística veio de uma figura. O tempo total foi568,5s emCPU2threads, sendo516,2s de predição nos24 exemplos. Isso não demonstra superioridade nem viabilidade automática no limiteKaggle. Os artefatos ficam em `outputs/v2_db_engineering_pilot/`. A comparação completa com os ramos neurais depende dos checkpoints do cluster.

Mudanças implementadas:

- Layout em thumbnail, extração de características e recortes neurais na **imagem original**. Propostas recursivas por separadores, sem afirmar que existe um detector de painéis aprendido.
- RootSIFT intra/interpainéis, shortlist de pares, limite global8000 features/48pares/16records, transformação para coordenadas originais, RANSAC, verificação reversa independente, textura e fotometria bidirecional.
- Tratamento de texto com backend explícito: heurística para referência; Tesseract opcional instalado; detector DBNet/OpenCV genérico opcional, com pesos públicos separados dos modelos de fraude. Nenhum fallback silencioso de backend.
- Associação complete-link por par de painéis, transformação e proximidade dos dois endpoints. Não une fraudes independentes somente por compartilharem um endpoint ou uma translação.
- Área mínima relativa ao painel; suporte neural nos dois endpoints, sem aceitar geometria apenas por um quality alto. Refinamento local, sem anexar componentes remotos. Fallback neural desativado na hipótese principal e avaliado separadamente.
- Inferência neural por painéis, com os mesmos checkpoints CNN/ViT/DINO já treinados. Layout/texto do cache clássico é reutilizado para não repetir o detector de texto em cada backbone.
- Caches bit-packed/float32 com hashes de fonte, configuração, checkpoint, modelo de texto, manifesto, índices e entradas. Progresso de extração/calibração é retomado somente sob os mesmos hashes.

## 1. Conferir paridade da v1

O pacote deve ser **o mesmo arquivo que produziu a submissão**, preservando seus pesos e fonte. A comparação usa32 imagens fixas da validação, não o teste, e previsões de referência já salvas. Ela mede concordância de instâncias/mascaras, não acurácia de fraude.

No cluster:

```bash
cd ~/T3-MC919
git pull --ff-only
export DATA_ROOT="$PWD/data/raw"
.venv/bin/python scripts/kaggle_parity.py prepare --data-root "$DATA_ROOT"
mkdir -p logs
sbatch --account=recod --partition=l40s slurm/parity.sbatch
```

Saídas: `outputs/parity_v1.zip`, `outputs/parity_cluster.csv`, `outputs/parity_cluster.parity.json`. O job usa1GPU,4CPUs,16GiB e limite30min. Se o lote já existe, preserve-o; não gere outra amostra para procurar concordância.

Suba `parity_v1.zip` como Dataset privado no Kaggle. Importe `notebooks/kaggle_parity.ipynb`, anexando o Dataset do **modelo v1 original** e o lote de paridade. Não anexe os dados oficiais da competição a esse notebook e não o submeta. GPU/InternetOff. Baixe `parity_kaggle.json` e compare com o JSON do cluster. `all_exact`, divergências de detecção e IoU de união ajudam a localizar diferenças de ambiente. A ausência de igualdade exata requer inspeção; diferenças pequenas de pixels não significam automaticamente uma falha de protocolo.

## 2. Rodar as ablações da v2

São exigidos os três checkpoints existentes:

```text
outputs/cnn/best.pt
outputs/vit/best.pt
outputs/pipeline_v1/dino/best.pt
```

E as pastas fornecidas `supplemental_images/` e `supplemental_masks/` dentro de `DATA_ROOT`. Se faltarem, extraia somente essas pastas do ZIP já baixado:

```bash
.venv/bin/python scripts/extract_supplemental.py \
  --archive data/archives/recodai-luc-scientific-image-forgery-detection.zip \
  --output-dir "$DATA_ROOT" --max-gb 2
```

Configuração com detecção de texto aprendida:

```bash
export V2_CONFIG=configs/pipeline_v2_db.yaml
export V2_OUT="$PWD/outputs/pipeline_v2_db"
bash slurm/submit_v2.sh
```

Esse é o padrão do wrapper. Antes de reservar recursos, ele baixa/verifica aproximadamente48,8MB de pesos públicos de **DBNet ResNet18/ICDAR2015**, usados exclusivamente para detectar texto. É um modelo genérico de texto, não um detector de fraude de outra equipe. A revisão histórica do OpenCVZoo, URL, SHA256 e licençaApache2.0 estão fixados em `src/forgery/text_regions.py` e `vendor/text_detection_db/provenance.json`. O diretório desse modelo foi posteriormente removido pelo upstream; sua manutenção atual não é presumida. O código não usa rede durante inferência nem troca silenciosamente por heurística se faltar o ONNX. Use `SKIP_TEXT_PREFETCH=1` somente se o arquivo já estiver disponível e íntegro.

O detector recebe os painéis nativos antes da redução utilizada pelo SIFT e usa os parâmetros do exemplo oficial:736², binarização0,3, confiança de polígono0,5, unclip2. Seus retângulos de exclusão são combinados com a heurística de escalas. Reconhecimento de palavras não é executado. O generic text detector também pode errar sobre figuras científicas: os diagnósticos continuam obrigatórios. A fonte original do método é [DBNet, AAAI2020](https://arxiv.org/abs/1911.08947).

Há um preset de menor custo, `configs/pipeline_v2_db_fast.yaml`, que altera somente a entrada do detector de texto para512². A inferência ONNX nessa resolução foi testada, mas sua qualidade no problema não foi medida. Use outro `V2_OUT` e refaça caches/calibração; não substitua essa configuração depois de congelar um modelo. A redução de custo não é uma garantia de cumprimento do limiteKaggle.

Para reproduzir a referência sem pesos adicionais:

```bash
export V2_CONFIG=configs/pipeline_v2.yaml
export V2_OUT="$PWD/outputs/pipeline_v2_heuristic"
bash slurm/submit_v2.sh
```

**Essa variante heurística já mostrou regressão no piloto; serve para ablação/reprodução.** Não reutilize o cache entre backends. A decisão de adicionar DBNet foi motivada pela inspeção qualitativa das falhas; qualquer medição posterior nesse mesmo subconjunto é desenvolvimento, não teste independente.

O wrapper faz preflight antes de reservar recursos e cria três jobs sequenciais:

1. CPU: protocolo suplementar obrigatório,8 controles negativos de quatro casos autênticos distintos da validação, evidências geométricas.
2. Uma GPU: inferência dos checkpoints CNN,ViT,DINO, um por vez; nenhum novo treinamento.
3. CPU:38 candidatos de pós-processamento escolhidos somente na validação, avaliação diagnóstica dos vencedores por backbone e comparação com os baselines antigos.

Limites por job:4CPUs,16GiB; CPU semGPU. Limites de tempo4h/3h/4h, ajustáveis paraCPU via `V2_CPU_TIME`/`V2_ANALYSIS_TIME`. Os limites são máximos, não tempos medidos nem consumo contínuo garantido. O perfil completo no cluster ainda precisa ser aferido. Não há exclusividade de nó nem paralelismo entre jobs dessa cadeia.

A grade tem2 variantes clássicas e12 por backbone: neural com2limiares×2áreas×2agrupamentos; híbrido semfallback com2áreas; híbrido comfallback; híbrido semassociação. A ablação neural admite componentes ou união por painel, pois origem e destino podem ser desconectados e ainda representar a mesma instância. Os limiares0,7/0,8 incluem os pontos operacionais anteriores de CNN/ViT e DINO; não foram escolhidos pelo privadoKaggle. Cada backbone escolhe seu próprio vencedor na mesma validação. A escolha global pode ser clássica ou neural. Os números são selecionados na validação, sujeitos a otimismo; não são teste independente.

Saídas principais:

```text
outputs/pipeline_v2_*/
  controls/{supplemental,negative_control}/
  evidence/{val,supplemental,negative_control}/{classical,cnn,vit,dino}/
  calibration/{search.csv,ablations.csv,selected.json,provenance.json}
  calibration/{classical,cnn,vit,dino}/
  diagnostics/{supplemental,negative_control}/{classical,cnn,vit,dino}/
  analysis_val/{summary.json,index.html,comparison.png,...}
```

Os controles sintéticos negativos não são estimativa do FPR real do Kaggle. Os suplementares permanecem diagnóstico separado, sem treinamento nem busca automática de parâmetros. O fluxo não consome o teste reservado nem submete ao Kaggle.

Para retomar depois de um limite de tempo, preserve os diretórios e as fontes. Se a extração ainda não terminou, reenvie a cadeia com as mesmas variáveis. Se só falta a análise, evite reservar outra GPU:

```bash
sbatch --account=recod --partition=l40s slurm/v2_analyze.sbatch
```

A análise verifica e reutiliza calibração/diagnósticos concluídos. Caches/progresso incompatíveis são recusados. Não execute dois jobs sobre o mesmo `V2_OUT` simultaneamente.

## 3. Novo treinamento e LeJEPA são opcionais

O treinamento supervisionado existente aceita `augmentation.version:2`. Os novos YAMLs `cnn_v2_training.yaml`, `vit_v2_training.yaml` e `dino_v2_training.yaml` mantêm arquitetura/otimizador e mudam a síntese: doadores autênticos apenas do treino e de casos/grupos distintos, composição por modalidade manual ou proxies explícitos de cor/aspecto, cópias parciais pequenas, textos/escalas repetidos legítimos. Não são introduzidas cópias inteiras de painel. Um CSV manual de modalidade só pode conter IDs do treino e seu hash é persistido na configuração do checkpoint. Os proxies não são rótulos biomédicos verdadeiros.

Esses treinos não fazem parte do wrapper padrão: primeiro compare os checkpoints já disponíveis. Rodar um novo treino usa `forgery train` e outro diretório de saída, dentro de alocaçãoSLURM apropriada; não execute no nó de login.

Exemplo opcional de **um** treino CNN, depois de encerrar os jobs anteriores:

```bash
export TRAIN_CONFIG=configs/cnn_v2_training.yaml
export TRAIN_OUT="$PWD/outputs/cnn_aug_v2"
.venv/bin/python scripts/cache_weights.py --configs "$TRAIN_CONFIG"
sbatch --account=recod --partition=l40s slurm/train_v2_optional.sbatch
```

O script pede1GPU,4CPUs,16GiB e até6h. Não lança uma grade de treinos. Para comparar os novos pesos em outro experimento, use `CNN_CHECKPOINT="$TRAIN_OUT/best.pt"`, outro `V2_OUT` e a mesma avaliação de desenvolvimento. Preserve os pesos e resultados anteriores.

O piloto autossupervisionado LeJEPA tem seus próprios pesos, objetivo, estatísticas e orçamento. Não é uma quarta rede de segmentação pronta nem participa automaticamente da seleção da v2. Consulte [lejepa.md](lejepa.md) para treino e proxy antes/depois.

## 4. Exportação e teste final

Depois de revisar os diagnósticos e decidir o candidato, exporte a seleção sem alterar limiares:

```bash
.venv/bin/python scripts/export_kaggle_v2.py \
  --selected "$V2_OUT/calibration/selected.json" \
  --output outputs/kaggle/hybrid_v2.zip
```

Suba o ZIP como Dataset privado e importe `notebooks/kaggle_submission_v2.ipynb`. Anexe somente uma versão do modelo e os dados oficiais. O notebook exige `sample_submission.csv`, mantém sua ordem/IDs, operaoffline e gera `submission.csv`, `submission.provenance.json` e diagnósticos porimagem. O detector de texto é empacotado quando selecionado; nenhum modelo é baixado durante inferência. A disponibilidade de LateSubmission continua sob controle do Kaggle.

**Antes de submeter, execute `notebooks/kaggle_v2_profile.ipynb` no Kaggle com o mesmo pacote e acelerador.** Ele mede oito suplementares sem abrir máscaras, incluindo I/O e RLE, e grava `v2_runtime_profile.json`. Não o submeta à competição. DBNet roda emCPU e pode consumir dezenas de segundos em figuras com muitos painéis; mais tempo por imagem pode inviabilizar o limite de quatro horas. O wrapper também grava `runtime_report.json` com tempos de cada ramo no cluster, que não são substitutos do perfil Kaggle. Um perfil pequeno não garante o tempo do teste oculto; não há garantia de cumprimento das quatro horas antes dessa medição.

O teste local tem comando separado, a executar somente quando todas as decisões estiverem encerradas:

```bash
.venv/bin/python -m forgery.pipeline_v2_cli freeze \
  --selected "$V2_OUT/calibration/selected.json" --split-dir splits --output "$V2_OUT/frozen.json"
# Apenas na decisão final, em alocação com recursos adequados:
.venv/bin/python -m forgery.pipeline_v2_cli final-test \
  --bundle "$V2_OUT/frozen.json" --data-root "$DATA_ROOT" \
  --output-dir "$V2_OUT/final_test" --device cuda
```

Ele usa o mesmo ledger exclusivo `splits/.holdout-used.json` dos fluxos anteriores. Uma falha após a reivindicação mantém o registro e exige investigação; não remova o ledger para repetir a avaliação.

## Fundamentação e limites

[SILA](https://www.nature.com/articles/s41598-022-21535-3) motiva painéis e tratamento de texto; [Amerini etal.](https://doi.org/10.1109/TIFS.2011.2129512) fundamenta SIFT/geometria. Os [relatos do primeiro](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/1st-place-solution) e [segundo](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/2nd-place-solutionsift-maching) motivam especialização e verificação, mas nosso sistema não reproduz seus detectores/embeddings ou corpus externo. Os limiares são hipóteses experimentais explícitas; não são apresentados como combinações comprovadas por esses trabalhos.

Testes sintéticos de engenharia não demonstram robustez biomédica. Resultados de submissão da v2 e benefício real do LeJEPA só poderão ser afirmados depois das execuções correspondentes.
