# V4: modalidades, faixas, recuperação autossupervisionada e máscaras alinhadas

Esta versão fica em `outputs/pipeline_v4/` e `results/pipeline_v4/`. O código,
pesos, seleção e caches V3/V3.1 permanecem preservados. Não há promessa de ganho
Kaggle: as ablações comparam cada contribuição ao controle V3.1 e a seleção
pode manter o controle se as mudanças piorarem o S oficial da validação.

## Arquitetura implementada

1. **Painéis e modalidade.** Um YOLOv8s/960 aprende cinco classes: microscopia,
   blot, macroscopia, gráfico e desconhecida. Outro YOLOv8s/960 detecta faixas
   verticais (*lanes*) nos blots. O detector de texto da V3.1 é reutilizado.
   Na ausência de uma detecção confiável, permanecem os painéis anteriores ou
   a figura completa. A busca global original continua disponível.
2. **Comparação de painéis, recortes e faixas.** Dois ResNet-34 independentes,
   inicializados no ImageNet, geram embeddings de 256 dimensões: um para blots,
   outro para as imagens visuais. Comparamos painéis distintos, recortes
   separados do mesmo painel e faixas de um ou mais painéis. Os embeddings
   propõem pares; não produzem diretamente uma máscara de fraude.
3. **Correspondência e verificação.** Mantemos a geometria SIFT/G2NN da V3.1.
   Os pares novos usam SIFT + LightGlue nas imagens visuais e ALIKED-n16 +
   LightGlue nos blots, com pesos genéricos congelados. RANSAC testa suporte
   espacial, escala, reflexão e erro de reprojeção. Há ainda uma hipótese de
   faixa sem pontos, submetida a limiares mais fortes de similaridade e
   concordância fotométrica; ela é identificada separadamente nos diagnósticos.
4. **Refinamento e instâncias.** Após o alinhamento, correlação local normalizada
   e textura verificam os pixels de cada região nas duas direções. O suporte
   pode crescer 12 pixels ao redor da proposta geométrica. Regiões sem suporte
   confiável mantêm a máscara geométrica; a hipótese fotométrica sem pontos
   não recebe esse fallback. As hipóteses são consolidadas por transformação
   e sobreposição para manter partes desconectadas na mesma instância.

O refinador é clássico e condicionado ao par alinhado. Não é um novo veto de
CNN/ViT à geometria. LightGlue/ALIKED não são finetunados nesta rodada; os
modelos aprendidos no domínio são os dois encoders contrastivos e os YOLOs.

## Dados disponíveis e autossupervisão

O grupo não dispõe de caixas manuais de painéis/modalidades/faixas. Por isso:

- Os recortes reais vêm **somente das autênticas do treino canônico**. As
  propostas de painéis são automáticas. Os nomes das modalidades são rótulos
  fracos por características visuais; casos ambíguos usam `unknown`. Esses
  nomes não equivalem a modalidades biológicas certificadas.
- Blots e suas caixas de faixas são gerados proceduralmente, variando bandas,
  fundo, contraste, inversão e razão de aspecto. Gráficos também são sintéticos.
- A divisão interna mantém grupos-fonte separados entre treino e validação
  interna dos modelos. Nenhuma imagem da validação canônica ou do teste entra
  na geração dos dados ou no treinamento.
- O SSL usa duas vistas do mesmo recorte, com sobreposição de origem conhecida.
  Crops preservam pelo menos 36% da área original em comum, antes das demais
  transformações. Pares de outros recortes do mesmo grupo não são tratados
  como negativos. Negativos similares no lote recebem maior penalização no
  objetivo contrastivo, sem anotações de fraude.

Uma página opcional `outputs/pipeline_v4/data/review.html` permite revisar as
classes dos recortes e baixar `reviewed_domains.csv`. Ela não exige servidor.
Se houver revisão, uma nova rodada deve usar outras pastas e
`V4_ANNOTATIONS=/caminho/reviewed_domains.csv`. O fluxo padrão não depende dessa
intervenção. A acurácia interna dos YOLOs mede esses alvos fracos/sintéticos,
não a qualidade das caixas em figuras científicas reais.

## Configuração inicial

Os valores estão em `configs/pipeline_v4.yaml`; são hipóteses fixadas antes da
nova rodada, não parâmetros já validados pelo Kaggle.

| Componente | Configuração |
|---|---|
| Painéis e faixas | YOLOv8s COCO, 960 pixels, batch 8, até 40 épocas, paciência 8 |
| Dados de cada YOLO | 4.000 composições de treino / 500 de validação interna |
| Encoders SSL | Dois ResNet-34 ImageNet, entrada 224, projeção 256 |
| Treino SSL | 50 épocas × 200 passos, batch 32 fontes / 64 vistas |
| Objetivo | Contraste multivista no estilo SupCon, temperatura 0,08 |
| Otimizadores | AdamW; YOLO lr 1e-3, decay 5e-4; SSL lr 3e-4, decay 1e-4, warmup/cosseno |
| Degradações SSL | JPEG Q50–100, redução a 25–100%, ruído σ0–20, blur e variações fotométricas |
| Geometria SSL | Crops, reflexões e rotações de 90°; não são máscaras de fraude |
| Recuperação | Top-6 por região; até 128 regiões e 64 pares, com orçamento para faixas e conteúdo |
| Matching novo | Até 2.048 pontos por recorte; reprojeção 2 px; ≥12 inliers visuais ou ≥6 em blots, razão ≥0,25 |
| Faixa sem pontos | Cosseno ≥0,96, correlação ≥0,90 e suporte texturado ≥64 pixels |
| Refinamento | Janela 9, correlação ≥0,65, desvio local ≥2, área mínima 16 pixels |

Para os encoders, o melhor checkpoint é escolhido pela recuperação top-1 na
validação interna, com desempate pela perda contrastiva. O estado genérico
inicial e as curvas ficam salvos. Esse proxy não substitui a avaliação de fraude.

Os limites de regiões/pares/pixels controlam memória e custo de inferência;
a rodada usa todos os grupos disponíveis no treino e toda a validação canônica.
Não é o piloto compacto de 32 imagens usado nos extras anteriores.

## Executar no cluster

Reutilize o ambiente compartilhado e os artefatos completos das versões
anteriores, incluindo os pesos em `outputs/matching_v3/detectors/` e a seleção
em `outputs/matching_v31/reports/selected.json`. Ter apenas `results/` não basta.

```bash
cd ~/T3-MC919
git pull --ff-only
source .venv/bin/activate
bash scripts/setup_v4.sh
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v4.sh
```

O setup faz os downloads públicos no headnode; não treina modelos. Conserva
PyTorch/CUDA e o OpenCV headless, instala LightGlue no commit fixado e usa o
Polars compatível com o processador do headnode. Os pesos genéricos têm hashes
conferidos. Os jobs não acessam a rede.

Se os caminhos forem outros, configure antes da submissão:

```bash
export DATA_ROOT=/caminho/para/pasta/com/train_images/e/train_masks
export V4_PARENT_V3="$PWD/outputs/matching_v3"
export V4_PARENT_V31="$PWD/outputs/matching_v31"
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v4.sh
```

Há nove submissões em uma cadeia serial: preparação CPU → YOLO painéis →
YOLO faixas → SSL visual → SSL blot → array de inferência → análise CPU →
robustez GPU → análise da robustez CPU. O array tem oito shards, concorrência 1.
Não há execução concorrente de treinos nem uso de múltiplas GPUs.

Cada job pede **4 CPUs e 32 GiB**, com **uma GPU apenas quando necessária**.
O aumento de RAM acomoda máscaras nativas e os pares. O limite é 8 h por treino,
12 h por shard de inferência/robustez e 4 h por etapa CPU. Esses limites não são
estimativas de duração. A rodada completa pode ocupar uma GPU por muitas horas;
uma previsão de meio dia a um ou dois dias é apenas uma ordem de grandeza,
dependente da fila, dos painéis encontrados e do hardware, ainda não medida.

```bash
squeue -u "$USER"
sacct -u "$USER" -X --format=JobID,JobName%25,State,Elapsed,ExitCode
tail -n 80 logs/t3-v4-*.out
```

Para excluir um nó com falha conhecida, use `EXCLUDE=nome-do-no` na submissão.
Se algum estágio falhar, leia seu log antes de repetir a cadeia. Depois que
não houver jobs antigos ativos, o mesmo comando reutiliza dados/modelos prontos,
retoma checkpoints SSL/YOLO e recupera as predições já seladas. Não execute duas
cadeias simultâneas sobre a mesma pasta. Mudanças de configuração/código exigem
novos `V4_OUT` e `V4_REPORTS`.

### Correção de gravação compartilhada — 3 de dezembro

Dois jobs no `dl-06` falharam ao fechar um JPEG, com `Errno 5`, embora um
teste isolado de escrita tenha passado. Há espaço/inodes globais disponíveis;
isso não identifica a causa nem comprova que o NFS esteja saudável sob carga.

A preparação agora codifica o JPEG em memória, escreve em um arquivo temporário
novo no mesmo diretório, chama `fsync`, confere os bytes por releitura e publica
com `os.replace`. JPEGs, rótulos YOLO, CSV, YAML e metadados recebem essa proteção.
Arquivos idênticos são reutilizados. Erros transitórios de I/O recebem no máximo
três tentativas; quota, espaço e permissão interrompem imediatamente. Nenhuma
imagem é descartada para contornar erro. O log `V4_STORAGE` identifica nó,
operação, arquivo e imagem-fonte. As definições de amostragem, modelos e JPEG
permanecem iguais; rótulos de texto usam LF explícito, como no cluster Linux.

Essa mudança protege os artefatos gerados, mas não repara o servidor NFS.
Como as fontes mudaram, a nova rodada deve usar outras pastas, preservando as
tentativas anteriores. Sem jobs V4 antigos ativos, execute:

```bash
cd ~/T3-MC919
git pull --ff-only
source .venv/bin/activate

srun --account=recod --partition=a5000 --nodelist=dl-06 \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:10:00 \
  .venv/bin/python scripts/check_v4_storage.py \
  --directory "$PWD/outputs/pipeline_v4_iofix/data/crops/train" --files 200 && \
V4_OUT="$PWD/outputs/pipeline_v4_iofix" \
V4_REPORTS="$PWD/results/pipeline_v4_iofix" \
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v4.sh
```

O teste é CPU, sem GPU, e remove somente os próprios arquivos. A cadeia só é
submetida se ele terminar com `STORAGE_OK`. Os resultados dessa rodada ficam
em `results/pipeline_v4_iofix/`. Para coletar e enviar depois:

```bash
.venv/bin/python scripts/collect_v4_results.py \
  --source outputs/pipeline_v4_iofix --output results/pipeline_v4_iofix && \
.venv/bin/python -c 'import json; assert json.load(open("results/pipeline_v4_iofix/collection.json"))["complete"], "Rodada incompleta"' && \
git add results/pipeline_v4_iofix && \
git commit -m "Resultados V4 com gravacao verificada" && git push
```

Para exportar essa rodada, indique a nova pasta explicitamente:

```bash
.venv/bin/python scripts/export_kaggle_v4.py \
  --experiment outputs/pipeline_v4_iofix --output outputs/kaggle/pipeline_v4_iofix.zip
```

Se o erro persistir, envie o log com `V4_STORAGE`; será necessário investigar o
armazenamento/cliente NFS e a quota individual com a administração do cluster.
O comportamento das APIs está documentado em
[fsync](https://docs.python.org/3.13/library/os.html#os.fsync) e
[replace](https://docs.python.org/3.13/library/os.html#os.replace).

## Evidências produzidas

As cinco variantes fixas são `v31_control`, `v4_no_retrieval` (refinamento sem
novos pares), `v4_no_lanes` (sem contribuição das hipóteses de faixa),
`v4_no_refine` e `v4_full`. As ablações reutilizam as propostas e correspondências
da mesma execução; não redistribuem o orçamento liberado por uma hipótese omitida.

As métricas incluem S oficial, detecção, falsos positivos, oF1 condicional e em
todas as forjadas, Dice da união, estratos por área/quantidade de instâncias,
comparações pareadas por grupo, galerias de ganhos/perdas e tempo por imagem.
O controle também é comparado ao RLE salvo da V3.1. Diferenças nesse controle
precisam ser analisadas antes de interpretar o ganho.

A seleção usa somente o S na validação canônica. Supplemental e controles
negativos são diagnósticos; o teste local permanece fechado. Os intervalos são
descritivos, pois a validação já foi reutilizada. A robustez é avaliada depois
da seleção, em 64 imagens balanceadas e dez condições, sem selecionar parâmetros
com esse resultado. Uma comparação adicional usa as mesmas imagens disponíveis
nos extras V3.1, evitando comparar médias de amostras diferentes.

A coleta ocorre ao final de cada job, inclusive em falhas. Depois de tudo terminar:

```bash
cd ~/T3-MC919
.venv/bin/python scripts/collect_v4_results.py
.venv/bin/python -c 'import json; r=json.load(open("results/pipeline_v4/collection.json")); print(r["complete"]); assert r["complete"], "Confira os logs: a rodada ainda nao esta completa"'
git add results/pipeline_v4
git commit -m "Resultados do pipeline V4 e robustez"
git push
```

São enviados somente relatórios, curvas, galerias, histórico dos treinos,
configurações e hashes. Dataset, pesos e caches continuam fora do Git.

## Exportação e teste reservado

Após a análise, o exportador gera um pacote offline próprio, sem sobrescrever
o ZIP da V3.1. Execute no headnode, que precisa de rede para obter os wheels:

```bash
.venv/bin/python scripts/export_kaggle_v4.py \
  --output outputs/kaggle/pipeline_v4.zip
```

O pacote contém `predict_kaggle_v4.py`, pesos, fontes, métrica e wheels. O
preditor lê os IDs em cada execução, confere os artefatos e gera proveniência;
não abre dados de treino ou rótulos. Ele executa somente a variante selecionada.

O teste reservado tem um estágio **separado e de uso único**. Depois de congelar
a escolha, pode ser executado em uma GPU alocada:

```bash
srun --account=recod --partition=a5000 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=12:00:00 \
  .venv/bin/python -m forgery.pipeline_v4 holdout --device cuda
```

Acrescente os mesmos caminhos/configuração caso tenha usado valores diferentes
dos padrões. Esse estágio mantém o marcador global de uso do holdout. Seus
resultados servem à avaliação final, não a novas escolhas de parâmetros.

## Fundamentos

- [Solução do primeiro colocado](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/1st-place-solution): recuperação especializada e comparação de faixas.
- [Solução do segundo colocado](https://github.com/oshima-yoppi/luc_pub): painéis/texto, SIFT e consolidação de instâncias.
- [SupCon, Khosla et al., NeurIPS 2020](https://arxiv.org/abs/2004.11362): objetivo contrastivo; aqui, os positivos vêm da mesma origem aumentada, sem classes humanas de fraude.
- [SimCLR, Chen et al., ICML 2020](https://arxiv.org/abs/2002.05709): aprendizado de representações por vistas aumentadas.
- [LightGlue, Lindenberger et al., ICCV 2023](https://github.com/cvg/LightGlue): correspondência de descritores locais.
- [ALIKED, Zhao et al., 2023](https://github.com/Shiaoming/ALIKED): pontos/descritores aprendidos, usados com pesos genéricos.

Os trabalhos fundamentam os componentes. A combinação, a geração procedural,
os orçamentos e os limiares desta V4 são decisões de implementação a avaliar.
