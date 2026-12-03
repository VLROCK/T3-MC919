# MC919 T3: detecção e localização de copy-move

Etapas 1 e 2 implementadas com seis baselines: **authentic, ORB, SIFT, DCT, U-Net/ResNet34 e ViT-S/16 com decoder linear**. O dataset real não acompanha o repositório; os testes automatizados usam imagens sintéticas. Resultados desses testes não são resultados da competição.

O **pipeline proposto** acrescenta RootSIFT por regiões, DINOv3 pequeno, fusão seletiva e associação em instâncias, mantendo os baselines separados. Inclui síntese de figuras/cópias somente no treino, quatro ablações, diagnóstico de domínio dos suplementares, cache verificado e execução SLURM CPU → GPU → CPU. Os comandos e limitações estão em [docs/pipeline.md](docs/pipeline.md). Comece com `bash scripts/setup_pipeline.sh` e, após definir `DATA_ROOT`, `bash slurm/submit_pipeline.sh`. Nenhum desses comandos avalia o teste reservado.

O protocolo científico, as escolhas e os papers estão em [docs/protocolo.md](docs/protocolo.md). Os parâmetros executáveis estão em `configs/`. A métrica original do Kaggle está preservada em `vendor/metric/` com versão e SHA-256. Nenhum peso treinado por terceiros na competição é utilizado.

## Executar no cluster informado

1. Clone o projeto em uma pasta compartilhada acessível pelos nós. O setup instala um Python 3.13 gerenciado pelo uv em `.python/`, no diretório compartilhado. Isso evita depender de `/usr/bin/python3.13`, que existe no headnode mas não nos nós de computação. O Python do sistema só inicializa o instalador no headnode. Prepare o ambiente no nó de login:

   ```bash
   git clone https://github.com/VLROCK/T3-MC919.git
   cd T3-MC919
   bash scripts/setup_cluster.sh
   ```

   Para migrar o ambiente antigo, preserve-o antes do setup: `mv .venv ".venv-headnode-only-$(date +%Y%m%d-%H%M%S)"`. Depois execute `bash scripts/setup_cluster.sh`. Dados, partições e caches de pesos permanecem em suas pastas. O runtime gerenciado deve ficar no mesmo caminho compartilhado durante o uso da `.venv`. Referência: [Python gerenciado pelo uv](https://docs.astral.sh/uv/guides/install-python/).

   O script instala **PyTorch 2.11.0 + torchvision 0.26.0, CUDA 12.8**, e registra `environment-cluster.lock.txt`; não treina modelos. Foram conferidas as wheels oficiais para Linux/Python 3.13. O driver informado, `570.181`, atende ao requisito CUDA 12.8. Fontes: [pares oficiais PyTorch/torchvision](https://pytorch.org/get-started/previous-versions/) e [compatibilidade NVIDIA](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html).

   Em outro ambiente, `PYTHON_BIN`, `TORCH_INDEX_URL`, `TORCH_VERSION` e `TORCHVISION_VERSION` permitem escolher uma combinação compatível sem editar o script. Para conferir um nó com uma alocação curta: `mkdir -p logs` e `sbatch slurm/probe.sbatch` usam uma GPU, 1 CPU, 2 GB e limite de dois minutos. A saída fica em `logs/t3-probe-<jobid>.out`.

2. Configure as credenciais seguindo https://github.com/Kaggle/kaggle-cli#authentication e aceite as regras da competição pelo navegador. Mantenha as credenciais fora do repositório. Consulte o tamanho antes do download:

   ```bash
   bash scripts/download_data.sh --list-only
   bash scripts/download_data.sh --output-dir data/raw --max-gb 5
   ```

   `--max-gb` limita o tamanho listado em GiB antes de iniciar. É feito um download do ZIP oficial; somente `train_images/` e `train_masks/` são extraídos e usados. O ZIP permanece em `data/archives/`. Caso já tenha baixado pelo navegador:

   ```bash
   .venv/bin/python scripts/download_data.py --archive /caminho/dataset.zip --output-dir data/raw --max-gb 5
   ```

   Se o Kaggle responder HTTP 429, pare as tentativas até terminar a pausa indicada pelo script. O downloader respeita `Retry-After` quando informado; caso contrário, estabelece uma pausa local de 15 minutos, sem garantir que o limite remoto já terá sido liberado. Não faz tentativas automáticas. A listagem tem intervalo de dois segundos entre páginas; páginas bem-sucedidas são salvas em `.cache/kaggle/competition-files.json` para retomar de onde parou. Listagens completas são reutilizadas por 24 horas, inclusive entre `--list-only` e o download, reduzindo chamadas à API. Execute apenas um downloader de cada vez. O modo `--archive` permite usar o ZIP baixado no navegador sem consultar a API do cluster.

3. Baixe os backbones públicos antes dos jobs, pois a execução SLURM opera sem acesso ao Hugging Face:

   ```bash
   .venv/bin/python scripts/cache_weights.py
   ```

   Execute com o mesmo usuário e caches acessíveis pelos nós. CNN: ResNet34/ImageNet. ViT: `vit_small_patch16_224.augreg_in21k_ft_in1k`, pré-treino ImageNet-21k e fine-tuning ImageNet-1k. O decoder de cada modelo é inicializado aleatoriamente.

4. Submeta o pipeline:

   ```bash
   # Primeiro, verifique a nova instalação em um nó: 1 CPU, 2 GB, nenhuma GPU.
   mkdir -p logs
   sbatch --wait slurm/check_environment.sbatch
   # Confira ENVIRONMENT_OK no arquivo logs/t3-env-<jobid>.out.

   export DATA_ROOT="$PWD/data/raw"
   bash slurm/submit_all.sh
   squeue -u "$USER"
   ```

   Os jobs são encadeados: preparo/EDA → quatro baselines clássicos → CNN/ViT → calibração. Configuração para sua conta: **`recod`, partição `l40s`, no máximo uma GPU, 4 CPUs e 16 GB de RAM por vez**. Os dois treinos usam array `0-1%1`; rodam sequencialmente. Preparo, clássicos e calibração não solicitam GPU. A GPU é liberada quando termina o treinamento. Cada treino tem limite inicial de seis horas, checkpoints por época e early stopping. Nenhum nó inteiro é reservado.

   Variáveis opcionais, sem modificar scripts:

   ```bash
   PARTITION=rtx8000 TRAIN_TIME=08:00:00 bash slurm/submit_all.sh
   # Para um teste rápido do pipeline real, com menos épocas:
   EPOCHS=5 bash slurm/submit_all.sh
   ```

   Use uma pasta de saída diferente para cada experimento: `OUTPUT_ROOT="$PWD/outputs/experimento2" bash slurm/submit_all.sh`. Jobs se recusam a sobrescrever checkpoints existentes sem retomada explícita. Cinco épocas são apenas um teste de execução e não equivalem à configuração de 30 épocas.

## Retomar um treino ou executar apenas um modelo

Crie `logs/` antes de chamar `sbatch` diretamente. Array `0` corresponde à CNN e `1` ao ViT:

```bash
mkdir -p logs
sbatch --array=0 slurm/train.sbatch
sbatch --array=1 slurm/train.sbatch

# Retomada após limite de tempo: use o mesmo diretório e configuração.
RESUME_CHECKPOINT="$PWD/outputs/vit/last.pt" sbatch --array=1 slurm/train.sbatch
```

Após treinos submetidos individualmente, execute a calibração quando ambos terminarem: `sbatch slurm/calibrate.sbatch`. Para calibrar somente um modelo, use o comando individual `forgery calibrate` mostrado abaixo dentro de uma alocação de CPU.

Para migrar uma retomada, copie **a pasta completa** do run, incluindo `best.pt`, `last.pt` e `validation_probabilities/`. O código verifica partições, configuração, melhor checkpoint e cache. A retomada acontece no começo da próxima época salva. Interrupção durante uma época perde apenas o trabalho posterior ao último checkpoint completo.

## Comandos individuais

```bash
.venv/bin/python -m forgery prepare --data-root data/raw --split-dir splits --seed 42
.venv/bin/python -m forgery eda --data-root data/raw --manifest splits/train.csv --output-dir outputs/eda
.venv/bin/python -m forgery baseline --data-root data/raw --manifest splits/val.csv --method authentic --output-dir outputs/authentic/val
.venv/bin/python -m forgery baseline --data-root data/raw --manifest splits/val.csv --method orb --config configs/orb.yaml --output-dir outputs/orb/val

bash train.sh --data-root data/raw --config configs/cnn.yaml --output-dir outputs/cnn --device cuda
bash train.sh --data-root data/raw --config configs/vit.yaml --output-dir outputs/vit --device cuda

.venv/bin/python -m forgery calibrate --data-root data/raw --manifest splits/val.csv --cache-dir outputs/vit/validation_probabilities --output-dir outputs/vit/calibrated
bash predict.sh --data-root data/raw --manifest splits/val.csv --method vit --checkpoint outputs/vit/best.pt --postprocess-config outputs/vit/calibrated/postprocess.json --output-dir outputs/vit/val_recheck

.venv/bin/python -m forgery evaluate --data-root data/raw --manifest splits/val.csv --predictions outputs/orb/val/predictions.csv --output-dir outputs/orb/evaluation
```

Para SIFT/DCT, troque `--method` e `--config`. Para limitar threads fora do SLURM: `python -m forgery --threads 2 baseline ...`. O relatório EDA fica em `outputs/eda/index.html`, acompanhado das figuras e tabelas; `notebooks/eda.ipynb` executa a mesma análise, sem duplicar sua lógica.

Em Windows, use `.venv\Scripts\python.exe`, `train.ps1` e `predict.ps1`. O ambiente local montado nesta sessão usa PyTorch CPU para verificação; os treinos completos foram preparados para o cluster.

## Dados e protocolo

Estrutura esperada:

```text
data/raw/
  train_images/authentic/*.png
  train_images/forged/*.png
  train_masks/*.npy
```

São aceitas pilhas de máscaras `N,H,W` ou `H,W,N`; cada plano permanece uma instância mesmo que tenha componentes desconectados. Arquivos NumPy são carregados sem pickle. O manifesto conserva hashes de imagens, pixels decodificados e máscaras.

O `case_id` padrão é o stem exato do arquivo, preservando zeros à esquerda. Caso os dados forneçam uma associação mais ampla entre imagens de um mesmo caso/artigo, crie `data/raw/case_mapping.csv` com `image_path,case_id` **antes do primeiro preparo**. O agrupamento une cases iguais e imagens com pixels decodificados idênticos. Contradições de classe em imagens idênticas são rejeitadas. Sem metadados de origem, não se afirma independência por artigo além desses grupos.

São gerados `splits/{train,val,test}.csv`, `manifest.csv` e `split_metadata.json`. Em conjuntos suficientes, 20 folds estratificados por grupo são reunidos em 14/3/3. Grupos indivisíveis podem causar desvios das proporções por imagem; os números efetivos são registrados. Um fallback determinístico atende fixtures pequenas. Reexecutar `prepare` verifica os dados/CSVs e reaproveita a divisão; alterações exigem outro diretório de splits.

A EDA usa apenas treino. Pesos usam treino; arquitetura, limiares e agrupamento usam validação. Todos os métodos preservam a geometria original para a métrica oficial. Os comandos de desenvolvimento recusam o teste mesmo quando seu CSV é renomeado.

`predictions.csv` inclui `image_id,case_id,annotation` para permitir casos com várias imagens. Quando `case_id` é único, também se produz `submission.csv` com exatamente `case_id,annotation`. O adaptador alinha IDs antes de chamar a métrica oficial, que internamente associa linhas pela posição.

## Avaliação final: somente depois das próximas etapas

O pipeline SLURM acima **não abre o teste para avaliar modelos**. Quando todas as decisões estiverem encerradas, congele os seis baselines e execute a avaliação uma única vez:

```bash
.venv/bin/python -m forgery freeze --cnn-checkpoint outputs/cnn/best.pt --vit-checkpoint outputs/vit/best.pt --cnn-postprocess outputs/cnn/calibrated/postprocess.json --vit-postprocess outputs/vit/calibrated/postprocess.json --output outputs/frozen.json
# Executar final-test em uma alocação GPU, não no nó de login:
.venv/bin/python -m forgery final-test --data-root data/raw --bundle outputs/frozen.json --output-dir outputs/final_test --device cuda
```

O bundle registra hashes de código, partições, configurações, pesos e calibração. `final-test` verifica arquivos reais e cria um registro exclusivo de consumo do teste. Se falhar após começar, o registro permanece com estado `running`: preserve-o e investigue a falha; repetir avaliações para ajustar o modelo viola o protocolo. Os resultados contêm S, métricas complementares e `predicoes_teste.csv` quando o identificador é único.

## Verificação

O novo experimento por painéis nativos, a verificação de paridade com o Kaggle e as ablações dos checkpoints existentes estão em [docs/pipeline_v2.md](docs/pipeline_v2.md). O piloto opcional de adaptação autossupervisionada está em [docs/lejepa.md](docs/lejepa.md).

Para exportar o híbrido e executar um notebook offline no Kaggle, consulte [docs/kaggle.md](docs/kaggle.md). A possibilidade de obter uma pontuação depende de submissões tardias estarem disponíveis na competição encerrada.

```bash
.venv/bin/python -m pytest -q
```

Os testes cobrem isolamento de casos/duplicatas, congelamento, máscaras, métrica oficial, matching, geometria, CNN/ViT com forward/backward, checkpoints e retomada de treino. Redes são testadas com entrada pequena e `pretrained=False`, sem acesso à rede. Também foi feito um smoke test separado com os dois backbones públicos pré-treinados em 512×512, registrado em `docs/pretrained_smoke.json`. O ambiente local verificado é registrado em `docs/validation_environment.json`; ele usa Python 3.12 e PyTorch CPU 2.15, enquanto o alvo do cluster é Python 3.13/PyTorch CUDA 2.11. A execução efetiva em GPU será verificada quando os jobs forem rodados no cluster.

## Investigação de localização

O experimento seguinte, com detectores próprios de painéis/texto e SIFT/G2NN,
está em [docs/matching_v3.md](docs/matching_v3.md). Execute
`bash scripts/setup_matching_v3.sh` e depois `bash slurm/submit_v3.sh` no cluster.

A correção controlada do G2NN, **V3.1**, reutiliza os layouts da V3 e executa
somente em CPU: `bash slurm/submit_v31.sh`. Veja
[docs/matching_v31.md](docs/matching_v31.md) para políticas, piloto e coleta.

Para os experimentos de paridade, máscara global versus painéis, veto neural,
um treino CNN e recuperação de pares com LeJEPA, consulte
[docs/mask_investigation.md](docs/mask_investigation.md).

Os dois extras (mapas de ativação e robustez a JPEG, reamostragem e ruído) usam
o pacote congelado da V3.1, sem retreinamento: `bash slurm/submit_extras.sh`.
Veja [docs/extras.md](docs/extras.md) para protocolo, orçamento e coleta dos resultados.

## Pipeline V4

A V4 acrescenta painéis por modalidade, detecção de faixas de western blot,
embeddings autossupervisionados por domínio, SIFT/ALIKED + LightGlue e
refinamento das máscaras alinhadas. A V3.1 permanece preservada como controle.
Sem caixas manuais adicionais, os detectores usam alvos fracos/sintéticos;
a revisão dos recortes é opcional e os embeddings não dependem desses rótulos
para formar os pares positivos. A rodada completa usa uma GPU por vez.

No cluster: `bash scripts/setup_v4.sh` e depois
`PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v4.sh`.
Os relatórios são coletados em `results/pipeline_v4/`. Consulte
[docs/pipeline_v4.md](docs/pipeline_v4.md) para configuração, retomada,
ablações, robustez, exportação e avaliação separada do teste reservado.

A atualização de 3 de dezembro adiciona gravação verificada e um teste de
armazenamento em lote após as falhas de I/O na preparação. Consulte a seção
de correção no mesmo documento; essa rodada usa as pastas `pipeline_v4_iofix`.
