# Piloto opcional de adaptação LeJEPA

LeJEPA é um objetivo de aprendizado autossupervisionado, compatível com diferentes encoders. Combina concordância entre views com SIGReg, que compara funções características empíricas com uma Gaussiana isotrópica em projeções aleatórias. A teoria do artigo depende das hipóteses formuladas pelos autores; não garante generalização em qualquer conjunto novo nem localização de copy-move. O DINOv3 já tem pré-treinamento autossupervisionado: aqui testamos **adaptação ao domínio**, não a adição de SSL a um modelo que nunca o utilizou.

Fontes primárias: [artigo, Balestriero e LeCun, 2025](https://arxiv.org/abs/2511.08544), [repositório dos autores](https://github.com/galilai-group/lejepa) e [exemplo mínimo](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md). A implementação deste projeto foi escrita a partir da fórmula matemática e conferida contra o exemplo; não importa nem redistribui o pacote de terceiros. O repositório de referência declara CC BY-NC 4.0. Este experimento é acadêmico; o pacote LeJEPA não foi acrescentado às dependências.

## Escopo e parâmetros

- Encoder **ResNet18 ImageNet-1k**, aproximadamente 11 milhões de parâmetros, com MLP `512→1024→128`. O custo permite um controle pequeno antes de experimentar adaptação de ViTs maiores.
- Somente imagens **autênticas da partição de treino**: até 1.665 originais, uma por grupo. O rótulo serve exclusivamente para filtrar as fontes; a loss não recebe rótulo de fraude. Nada de validação, teste reservado, suplementares ou imagens externas adicionais.
- Duas views 224×224 da **mesma crop espacial** de uma imagem, com alterações leves de intensidade, cor, orientação, blur/JPEG. Evitamos tornar crops de painéis biologicamente diferentes um par positivo. Essa adaptação é uma hipótese específica do domínio; não reproduz o protocolo ImageNet/multicrop do artigo.
- **Batch real de 32**, `drop_last=True`, sem acumulação de gradientes. SIGReg usa a distribuição dos 32 exemplos em cada view, e acumulação de batches pequenos não equivale a esse tamanho de amostra.
- `λ=0,05`, 256 direções unitárias aleatórias, 17 pontos em `[0,3]`, quadratura trapezoidal simétrica, perdas em float32; BF16 apenas no encoder em GPU.
- AdamW constante: LR `3e-5` encoder, `3e-4` projector, weight decay `1e-4`, seed 42. No máximo 20 épocas e 2h50 de loop interno, com job de três horas, uma GPU L40S, quatro CPUs, 16 GiB RAM e dois workers.

A loss é `(1−λ)·invariância + λ·SIGReg`. As médias da função característica são tomadas por view sobre os exemplos reais, não sobre views misturadas. Não há teacher EMA ou stop-gradient no objetivo. `best.pt` é selecionado pelo menor valor médio de **loss SSL de treino**; isso não é S nem evidência de melhor detecção. `last.pt` permite retomar de uma época concluída; uma época parcial interrompida pelo limite de tempo não é selecionada.

## Execução opcional no cluster

Este piloto não faz parte da submissão padrão da v2. O prefetch roda no nó com internet, em CPU, antes de solicitar GPU:

```bash
cd ~/T3-MC919
.venv/bin/python scripts/cache_lejepa_weights.py
mkdir -p logs
export DATA_ROOT="$PWD/data/raw"
export LEJEPA_OUT="$PWD/outputs/lejepa_v1"
sbatch slurm/lejepa.sbatch
```

O job opera offline. Para retomar, preserve todos os arquivos e use o mesmo ambiente/configuração:

```bash
export LEJEPA_RESUME="$LEJEPA_OUT/last.pt"
sbatch slurm/lejepa.sbatch
```

Não execute um segundo job para o mesmo diretório enquanto o anterior estiver ativo. Uma retomada mantém os hashes do CSV canônico, fontes selecionadas, configuração e inicialização genérica.

Saídas: `ssl_sources.csv`, `provenance.json`, `history.json`, `training_summary.json`, `best.pt` e `last.pt`. O histórico registra desvio padrão, rank efetivo, covariância e sinal de colapso no espaço projetado; essas estatísticas também não substituem avaliação downstream. A API `FrozenLeJEPAEncoder(checkpoint, device).encode(rgb_crop)` devolve um vetor L2-normalizado de 512 dimensões do encoder congelado para futura recuperação/verificação de pares, sem produzir máscara ou escore de fraude. A mesma API também aceita a inicialização genérica `.cache/lejepa/resnet18_imagenet.pt`, permitindo comparar antes/depois com exatamente o mesmo pré-processamento.

Para decidir se a adaptação ajuda, será necessário comparar o encoder genérico e o adaptado no mesmo problema de pares/correspondência, usando exclusivamente desenvolvimento permitido. Os suplementares permanecem diagnóstico separado; o teste reservado permanece fechado. Sem essa avaliação, o piloto não substitui o ramo principal nem participa da seleção automática de uma submissão.

Os testes locais conferem a quadratura SIGReg contra uma implementação NumPy independente, gradientes por diferenças finitas, ausência de pooling incorreto entre views, colapso, isolamento das partições e ciclo de checkpoint/retomada com um encoder sintético pequeno. Não foi executado treinamento real do piloto nem aferida sua performance no Kaggle.

## Proxy fixo antes/depois

Depois de o job SSL terminar, compare o encoder genérico e o adaptado em até64 autênticas da validação, sem escolher outro checkpoint ou ajustar o detector por esse resultado:

```bash
srun --account=recod --partition=l40s --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --mem=4G --time=00:15:00 \
  .venv/bin/python scripts/probe_lejepa.py --data-root "$DATA_ROOT" \
  --generic .cache/lejepa/resnet18_imagenet.pt --adapted outputs/lejepa_v1/best.pt \
  --output-dir outputs/lejepa_proxy_v1 --device cpu --threads 2
```

O lote é fixo porseed42 e grupos distintos. Cada caso fornece duas vistas da mesma crop. Ambos os encoders recebem o mesmo preprocessing128px e são avaliados congelados. `proxy.json` registra retrievaltop1 bidirecional, empates, similaridade positiva, negativo mais próximo, margens e estatísticas do descritor; `per_case.csv` permite inspecionar falhas. O parâmetro `--input-size224` existe para um protocolo alternativo explícito, não para procurar o melhor escore no mesmo lote.

Esse proxy não calcula máscaras, S ou acurácia de fraude. Mesmo uma melhora de retrieval não prova ganho no Kaggle; a integração de embeddings adaptados ao detector ainda dependerá de uma ablação downstream separada.
