# Extras: ativações e robustez da V3.1

Esses experimentos reutilizam o pacote **exatamente exportado para o Kaggle**, por padrão `outputs/kaggle/hybrid_v31.zip`. Não há novo treinamento ou escolha de limiares. O relatório entregue e os módulos congelados das versões anteriores permanecem preservados.

## O que será visualizado

- **Eigen-CAM dos dois YOLOs da V3.1:** primeira componente principal das ativações do bloco SPPF, durante a chamada real de inferência. O padding é removido usando o tamanho efetivo da entrada. Isso mostra características de painéis/texto; não é atenção de Transformer nem probabilidade de fraude. O sinal da PCA é orientado pela ativação média e cada mapa é normalizado individualmente. Intensidades de mapas diferentes não devem ser comparadas diretamente.
- **Grad-CAM opcional da CNN baseline:** usa `outputs/cnn/best.pt`, quando disponível. O alvo é a média dos logits na região prevista com probabilidade ≥0,5; se ela estiver vazia, usamos o 1% superior dos pixels válidos. O GT não participa do alvo. A análise usa float32, sem otimizador ou atualização dos pesos.
- A galeria inclui imagem/GT, ativações e a máscara final da V3.1. SIFT/RANSAC são métodos geométricos, não possuem pesos aprendidos para visualizar dessa forma. O Grad-CAM da CNN é identificado como baseline, separado dos modelos da submissão.

As escolhas seguem [Eigen-CAM, Muhammad e Yeasin, IJCNN 2020](https://arxiv.org/abs/2008.00299) e [Grad-CAM, Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391). Os mapas YOLO usam uma vista de 640 pixels; a robustez mantém o fluxo completo, incluindo texto em 640 e 1.280. São visualizações posteriores à inferência; não provam causalidade ou localização correta.

## Protocolo de robustez

A avaliação pareada segue a motivação de estudar corrupções comuns de [Hendrycks e Dietterich, ICLR 2019](https://github.com/hendrycks/robustness). Os níveis abaixo são escolhas deste experimento, não uma reprodução do ImageNet-C.

| Família | Condições fixas |
|---|---|
| Referência | Imagem original |
| JPEG | Qualidade 90, 70 e 50; subamostragem 4:2:0 |
| Resolução | Redução para 75%, 50% e 25% com Lanczos; recomposição ao H×W original com bicúbica |
| Ruído | Gaussiano aditivo, sigma 5, 10 e 20 na escala RGB 0–255; arredondamento e clipping |

Preservar H×W mantém as mesmas máscaras GT e instâncias mínimas: esse teste mede perda por reamostragem, não a mudança do tamanho nativo da entrada. A realização do ruído é fixa por imagem e escalada entre severidades. Os painéis, texto e correspondências são **recalculados em cada imagem corrompida**, sem aproveitar o layout da original.

O padrão seleciona 64 imagens da **validação canônica**, 32 de cada classe, por hash e semente 2026. Todas passam pelas dez condições, totalizando 640 inferências; oito casos desse mesmo subconjunto geram as ativações. A seleção não usa o desempenho. O teste reservado permanece fechado. Como a amostra é balanceada, seu baseline authentic é 0,5 e seu S original pode diferir dos 0,7428 da validação completa.

São salvos S oficial, ΔS, intervalo descritivo pareado por grupo/caso (2.000 reamostragens), acurácia, precisão, revocação, F1, matriz de confusão, falsos positivos, oF1 condicional, mudanças de detecção e IoU com a máscara original. A IoU média exclui casos vazios em ambas as condições para evitar inflação. Os intervalos não transformam essa amostra reutilizada de validação em teste independente. Não há ajuste do detector com esses resultados.

## Rodar no cluster

Pré-requisitos: dados extraídos, ambiente já usado na V3.1 e ZIP exportado no caminho padrão. Nenhuma instalação adicional de pacote CAM é necessária. O preflight roda no headnode, verifica fontes/ambiente/manifesto e imagens selecionadas, sem carregar modelos. A inferência fica no nó alocado.

```bash
cd ~/T3-MC919
git pull --ff-only
source .venv/bin/activate
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_extras.sh
```

Solicita **uma GPU, 4 CPUs, 16 GiB e até 90 minutos**, com orçamento interno de 80 minutos. Usando o perfil anterior de 32 imagens, uma estimativa inicial é **20–60 minutos**, além da fila; imagens com mais pontos, scoring e I/O podem alterar esse tempo. Não é uma medição destes experimentos. Os mapas isolados tendem a custar poucos minutos; a maior parte do trabalho está nas 640 inferências de robustez.

Alternativa econômica, com 32 imagens e 320 inferências:

```bash
SAMPLES=32 EXTRAS_OUT="$PWD/outputs/extras_quick" \
  EXTRAS_REPORTS="$PWD/results/extras_quick" \
  PARTITION=a5000 ACCOUNT=recod bash slurm/submit_extras.sh
```

Somente mapas (limite SLURM de 20 minutos), ou somente robustez:

```bash
MODE=maps PARTITION=a5000 ACCOUNT=recod bash slurm/submit_extras.sh
# Rode o próximo apenas depois de o job anterior terminar, para reutilizar a mesma pasta.
MODE=robustness PARTITION=a5000 ACCOUNT=recod bash slurm/submit_extras.sh
```

`CNN_CHECKPOINT=none` desativa o Grad-CAM opcional; `CNN_CHECKPOINT=/caminho/best.pt` indica outro checkpoint CNN explicitamente. `EXTRAS_PACKAGE` e `DATA_ROOT` ajustam os caminhos, sem alterar a configuração selecionada da V3.1. Use novas pastas de saída/coleta se mudar amostra, parâmetros, checkpoint ou ambiente. Execuções simultâneas não podem escrever na mesma saída.

O cache salva cada predição atomicamente e valida seu conteúdo. Se o limite de tempo for atingido, repita o **mesmo comando**: predições prontas e mapas completos são reutilizados. Uma execução incompleta fica marcada como tal, mesmo que alguns relatórios tenham sido coletados.

## Acompanhar e devolver resultados

```bash
squeue -u "$USER"
sacct -u "$USER" -X --format=JobID,JobName,State,Elapsed,ExitCode --parsable2
# Substitua JOB pelo identificador impresso:
tail -n 50 logs/t3-extras-JOB.out
```

Os pequenos resultados são coletados automaticamente em `results/extras_v1/`:

- `robustness/summary.csv`, `per_image.csv` e curvas/exemplos em PNG/PDF;
- `maps/figures/` com mapas e a identificação da camada/alvo, além de `maps/index.csv`;
- configuração, IDs do subconjunto, hashes, ambiente, status de conclusão e logs.

Pesos, dataset e cache de predições continuam em `outputs/` e não entram na coleta. Para publicar somente os relatórios:

```bash
cd ~/T3-MC919
git add results/extras_v1
git commit -m "Resultados dos extras de ativacao e robustez"
git push
```

Se usar a alternativa econômica, troque o caminho por `results/extras_quick`. Os novos experimentos são separados do relatório entregue; eventuais conclusões dependem das saídas reais do cluster.
