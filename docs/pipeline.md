# Pipeline proposto: correspondências, DINO e instâncias

Esta implementação é um experimento separado dos baselines. Seus resultados reais serão produzidos no cluster; os testes locais de engenharia e os exemplos sintéticos não são resultados do benchmark. Os CSVs em `splits/` e a métrica oficial são preservados.

## Abordagem implementada

1. **Regiões candidatas:** a imagem inteira permanece disponível. Separadores quase constantes, claros ou escuros, propõem painéis; a extração de pontos também utiliza os recortes, com orçamento compartilhado. Este é um procedimento heurístico, **sem YOLO ou SAM**. Ele pode falhar em figuras sem separadores e não determina a modalidade experimental.
2. **Correspondências:** RootSIFT, exclusão espacial antes da escolha de vizinhos, múltiplos candidatos, estimação afim robusta e decomposição espacial. A razão de inliers é calculada no suporte local dos dois trechos, permitindo transformações independentes na mesma imagem. Há refinamento fotométrico após alinhamento e controles sobre escala, anisotropia e número de hipóteses. CLAHE, espelhamento e exclusão heurística de texto são opções explícitas, desativadas inicialmente.
3. **Segmentação:** DINOv3 ViT-S/16 público genérico, com tokens espaciais e um decoder pequeno de 64 canais, combinado com características RGB em resolução maior. A saída retorna às coordenadas originais, removendo o preenchimento antes da interpolação.
4. **Fusão:** correspondências geométricas confiáveis podem sobreviver mesmo com baixo suporte da rede. As demais precisam de suporte neural. A rede refina uma vizinhança limitada dos grupos geométricos; componentes ambíguos não são anexados a várias instâncias. Regiões neurais remanescentes podem entrar por um limiar mais conservador.
5. **Instâncias:** cada hipótese geométrica preserva os dois extremos da cópia em uma máscara, mesmo desconectados. Um agrupamento com compatibilidade completa elimina hipóteses redundantes, evitando unir grupos distintos por uma ponte transitiva. O fallback exclusivamente neural ainda usa uma máscara global por padrão: **essa parte não recupera a identidade de múltiplas cópias**.

A implementação e seus parâmetros ficam em `src/forgery/matching.py`, `hybrid.py`, `neural.py`, `configs/hybrid.yaml` e `configs/dino.yaml`. A associação/fusão é uma proposta experimental do grupo, não uma reprodução integral de um vencedor ou artigo.

## Parâmetros iniciais

| Bloco | Configuração |
|---|---|
| RootSIFT | maior lado 1024; contraste 0,005; até 6000 pontos por extração e 8000 no total; razão 0,8; cinco vizinhos |
| Limites geométricos | 12000 pares; 16 registros; RANSAC com tolerância 3 pixels; mínimo 8 inliers, ou 6 em faixas estreitas |
| Painéis | até 12 propostas; imagem inteira sempre incluída; upscale local limitado a 2× |
| DINOv3 | `vit_small_patch16_dinov3.lvd1689m`; entrada 768; cinco prefix tokens removidos corretamente; grade espacial 48×48 |
| Decoder | projeção para 64 canais, características RGB em 1/4 da entrada, convoluções e interpolação final |
| Treino | até 20 épocas; três com encoder congelado; depois somente últimos dois blocos e normalização final treináveis |
| Otimização | AdamW; encoder 1e-5; decoder 3e-4; weight decay 1e-4; decaimento cosseno; paciência 5; clip 1 |
| Batch/perda | batch 1, acumulação 16; AMP em CUDA; 0,5 BCE + 0,5 Dice, Dice somente nas positivas; padding ignorado |
| Fusão inicial | limiar 0,65; fallback 0,85; crescimento limitado a 12 pixels originais; área mínima 16 pixels |
| Calibração | 48 candidatos no total entre quatro ablações; valores e limites explícitos no YAML |

Esses valores são escolhas iniciais. As alternativas de contraste 0,02/0,005/0,001 podem ser estudadas em novos YAMLs/experimentos, mas **não há uma busca automática oculta** que multiplique o custo. O limiar efetivo do fallback é o máximo entre `threshold` e `fallback_threshold`.

`configs/dino_v2.yaml` é uma alternativa explícita ViT-S/14 com entrada 672 e grade 48×48. Não há troca automática de backbone. `configs/hybrid_lightglue.yaml` compara **SIFT + LightGlue genérico**, em CPU para manter o mesmo caminho numérico entre cache e inferência final. ALIKED, PatchMatch, EfficientLoFTR, detector aprendido de faixas/painéis e ViT com afinidades aprendidas permanecem alternativas futuras; não estão apresentados como componentes já avaliados.

## Aumentação sem vazamento

O `ForgeryDataset` aplica as novas transformações somente no treino. Os doadores de painéis vêm do mesmo manifesto de treino e excluem casos, grupos e hashes conhecidos iguais ao item base. A validação não recebe síntese.

- Cópia interna em imagens autênticas, anotando origem e destino; probabilidade 0,35. A área por retângulo é sorteada em escala logarítmica entre 0,1% e 4%. A mediana da união se aproxima da escala observada na exploração, sem estabelecer uma distribuição ótima.
- Figuras com dois ou quatro painéis completos, preservando proporções e máscaras. Cópia entre painéis de composições autênticas com probabilidade 0,35.
- Negativos compostos de painéis autênticos distintos, sem rotular repetições biológicas legítimas como manipulação.
- Reflexões, rotações, pequenas variações de brilho/contraste, blur com probabilidade 0,1 e JPEG com probabilidade 0,15 (qualidade 80–100).

Transformações não criam uma máscara positiva quando a cópia não altera pixels. Rotações que não cabem em imagens estreitas preservam o recorte com uma transformação compatível. Uma composição é recusada se o redimensionamento eliminar a única região positiva de um doador. A supervisão da rede é a união semântica; a identidade das instâncias é tratada na etapa de correspondência/associação.

## Rodar no cluster

No headnode, usando a `.venv` com o Python compartilhado já configurado:

```bash
cd ~/T3-MC919
git pull --ff-only
bash scripts/setup_pipeline.sh
export DATA_ROOT="$PWD/data/raw"
export PIPELINE_OUT="$PWD/outputs/pipeline_v1"
```

`DATA_ROOT` precisa conter `train_images/` e `train_masks/`. Se o caminho for outro, altere somente essa variável. O setup reaproveita o PyTorch existente que satisfaz os requisitos, atualiza o código/dependências e não treina no login node.

Se a extração anterior incluiu somente treino, acrescente os suplementares do ZIP que já foi transferido, sem baixar novamente ou substituir o treino:

```bash
.venv/bin/python scripts/extract_supplemental.py \
  --archive data/archives/recodai-luc-scientific-image-forgery-detection.zip \
  --output-dir "$DATA_ROOT" --max-gb 2
```

Se o ZIP estiver em outro local, ajuste `--archive`. A extração ignora os dados de teste do Kaggle, preserva arquivos idênticos e recusa substituir arquivos diferentes.

Submeta o experimento:

```bash
bash slurm/submit_pipeline.sh
```

Antes de qualquer `sbatch`, o script verifica a estrutura dos dados, CSVs, configurações e diretório de saída. Em seguida, baixa/verifica os pesos públicos na CPU do headnode. O DINOv3 pequeno usado aqui foi baixado e carregado no ambiente de desenvolvimento sem credenciais adicionais; se o serviço solicitar acesso, aceite os termos no model card e configure `hf auth login` localmente, sem colocar tokens no repositório. Uma falha de acesso interrompe a submissão antes de reservar GPU.

A cadeia é **CPU → uma GPU → CPU**, sequencial:

1. Auditoria dos CSVs, preparação do diagnóstico suplementar e correspondências clássicas.
2. Probe sintético de memória; treino DINO; perfil de inferência em oito imagens da validação, sem pontuar acurácia; mapas dos suplementares.
3. Importação dos mapas do melhor checkpoint, calibração, ablações e análises. A calibração não reserva GPU e não repete inferência neural.

Cada job pede quatro CPUs e 16 GiB de RAM. Só o segundo pede uma L40S; seu limite inicial é seis horas, configurável por `PIPELINE_TRAIN_TIME`. As duas outras etapas têm limites de duas e quatro horas. Um limite de parede não é uma estimativa de duração. O probe mede um forward/backward, enquanto o histórico registra memória e tempo durante o treinamento real.

O script imprime os três IDs e o comando `squeue`. Em falha parcial de submissão, cancela apenas os IDs recém-criados. Não submete o teste final. Para evitar o pager no acompanhamento:

```bash
squeue -u "$USER"
sacct -j ID_PREPARE,ID_DINO,ID_ANALYSIS --format=JobID,JobName,State,Elapsed,ExitCode -P
tail -n 80 logs/t3-pipe-dino-ID_DINO.out
```

Se o treino atingir o limite, o último checkpoint completo fica preservado. A retomada é explícita e mantém a configuração original:

```bash
export RESUME_CHECKPOINT="$PIPELINE_OUT/dino/last.pt"
PIPELINE_TRAIN_TIME=08:00:00 bash slurm/submit_pipeline.sh
```

Não reutilize um diretório já calibrado para outro experimento. Se código/configurações de extração mudaram, crie um novo `PIPELINE_OUT`, pois os hashes invalidam caches antigos.

Para a comparação opcional LightGlue:

```bash
INSTALL_LIGHTGLUE=1 bash scripts/setup_pipeline.sh
export HYBRID_CONFIG=configs/hybrid_lightglue.yaml
export PIPELINE_OUT="$PWD/outputs/pipeline_lightglue_v1"
bash slurm/submit_pipeline.sh
```

A dependência está fixada em um commit público. O prefetch explícito baixa os pesos SIFT genéricos; a inferência exige cache disponível e não baixa pesos. Esse comparador acrescenta custo em CPU e deve ser acompanhado separadamente.

## Resultados e cuidados estatísticos

Os principais arquivos serão:

```text
outputs/pipeline_v1/
  domain_protocol/{diagnostic.csv,excluded.csv,provenance.json}
  dino/{best.pt,last.pt,history.json,training_summary.json}
  memory_probe.json
  prototype_profile.json
  evidence_val/{classical,neural}/
  calibration/{search.csv,ablations.csv,calibrated.json,calibration_provenance.json}
  calibration/{classical,neural,hybrid_no_graph,hybrid}/
  analysis_val/{summary.json,per_image.csv,per_case.csv,strata.csv,index.html,examples/}
  domain_evaluation/
  analysis_domain/
```

As quatro ablações são correspondência isolada, DINO isolado, híbrido sem associação e híbrido completo. Cada uma escolhe seus próprios parâmetros na mesma validação. Por padrão, o maior `S` determina a variante final; ela pode ser apenas clássica ou neural se o híbrido não melhorar. Empates preservam a alternativa anterior, favorecendo a mais simples. O aprendizado do checkpoint usa uma política neural fixa declarada antes do treino; a calibração posterior não procura novamente todas as épocas pelo escore híbrido. Essa limitação fica registrada.

Os escores são calculados pelo código oficial sem modificações. A busca é transmitida por imagem para limitar RAM; o escore de cada variante escolhida é conferido novamente contra a avaliação oficial do conjunto inteiro. Os números são selecionados na validação, não estimativas independentes de teste.

Probabilidades permanecem em float32. A proveniência verifica hashes do checkpoint, índice, cada NPZ, configuração, fonte da implementação e pesos opcionais do matcher. Caches de probabilidades legados sem hash do produtor são recusados na importação: pode-se recomputar o ramo neural do checkpoint, sem retreinar. A calibração e seu arquivo de seleção também são vinculados por hashes.

O diagnóstico calcula complementaridade, bootstrap pareado por caso, estratos por número/tamanho de instâncias, proporção da imagem e máscaras pequenas; inclui galeria GT/predição e um template de modalidade/layout. Para acrescentar rótulos manuais, use `analyze --strata-csv caminho.csv`, sempre sem alterar o teste. Os intervalos são descritivos e não corrigem seleção de modelos ou múltiplas tentativas.

Os suplementares são um **diagnóstico separado, sem treinamento ou escolha automática de hiperparâmetros**. Na cópia local, das 48 entradas, quatro foram excluídas por colisão de identificador com treino/validação e 44 permaneceram. A exclusão por nome é conservadora: não prova origem idêntica nem verifica todas as possíveis relações semânticas. Os 44 exemplos restantes são todos forjados; esse conjunto mede cobertura/localização nesse domínio, mas não estima falsos positivos em autênticas. Seu escore não deve ser comparado diretamente ao `S` da validação balanceada de outra forma. Se os suplementares estiverem ausentes, a análise é pulada e essa ausência fica registrada; não é apresentada como avaliação concluída.

O perfil de oito imagens usa a configuração inicial do protótipo. Tempos de fusão sobre cache não são latência completa, nem comparações diretas CPU/GPU. O histórico de treino e a avaliação final fornecem medidas adicionais com seus respectivos escopos.

## Congelar e avaliar o teste uma única vez

Depois de revisar os resultados de desenvolvimento, congele os artefatos:

```bash
.venv/bin/python -m forgery.pipeline_cli freeze \
  --calibrated "$PIPELINE_OUT/calibration/calibrated.json" \
  --checkpoint "$PIPELINE_OUT/dino/best.pt" --split-dir splits \
  --output "$PIPELINE_OUT/frozen.json"
```

Somente quando o modelo final estiver decidido:

```bash
export PIPELINE_BUNDLE="$PIPELINE_OUT/frozen.json"
export PIPELINE_FINAL_OUT="$PIPELINE_OUT/final_test"
bash slurm/submit_pipeline_final.sh
```

O wrapper escolhe job CPU se a variante final for clássica, reservando GPU para as demais. Ambos os CLIs usam o mesmo registro exclusivo `splits/.holdout-used.json` e respeitam registros antigos de consumo. Se houver falha depois do início, o registro permanece `running`: preserve-o e investigue, sem apagar para repetir avaliações.

A saída compara o pipeline com `authentic`, exporta métricas oficiais e `predicoes_teste.csv`. Quando originais/forjadas compartilham `case_id`, o CSV de duas colunas usa o `image_id` único como identificador local, com `id_mapping.csv` preservando a correspondência. O comando `forgery evaluate` reconhece esses IDs locais. Isso não altera os IDs do teste do Kaggle.

Inferência sem rótulos em uma pasta de imagens, usando o bundle congelado no mesmo ambiente de arquivos:

```bash
bash predict_pipeline.sh --bundle "$PIPELINE_BUNDLE" \
  --images /caminho/para/imagens --output "$PIPELINE_OUT/submission.csv" --device cuda
```

Nesse caso `case_id` vem do nome de cada imagem, sem extensão, e precisa ser único. Nenhuma métrica é calculada. Checkpoints neurais são autocontidos; o bundle verifica os arquivos congelados e os pesos opcionais LightGlue. Os caminhos do bundle são absolutos: migrar a execução para outro filesystem/notebook exige transportar e verificar os mesmos artefatos, sem editar pesos ou o pós-processamento selecionado.

## Fundamentação e escopo

- [SILA, Scientific Reports 2022](https://www.nature.com/articles/s41598-022-21535-3): organização por painéis, tratamento de texto e correspondência em imagens científicas.
- [Amerini et al., IEEE TIFS 2011](https://doi.org/10.1109/TIFS.2011.2129512): correspondência SIFT e recuperação de transformações para copy-move.
- [LightGlue, ICCV 2023](https://github.com/cvg/LightGlue): matcher opcional, pesos públicos genéricos e implementação fixada.
- [DINOv3, 2025](https://arxiv.org/abs/2508.10104) e [model card do backbone](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m): representação espacial e origem do pré-treinamento.
- [Primeiro colocado](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/1st-place-solution), [segundo colocado](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/2nd-place-solutionsift-maching), [quarto colocado](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/4th-place-solution) e [quinto colocado](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/5th-place-solution-dinov3-semantic-segmentation): inspiração de engenharia e evidências relatadas pelos autores, não experimentos nossos.

Não são usados dados externos adicionais, pesos de fraude treinados por terceiros na competição ou corpus de milhões de artigos. CLAHE, decoder, síntese, fusão e parâmetros são opções experimentais explicitadas, sem atribuir sua combinação exata a um paper. Ainda será necessário verificar se o novo pipeline melhora os baselines.
