# Investigação das máscaras: paridade, vistas e apoio neural

Esta rodada investiga a queda da V1 entre validação (0,6087) e Kaggle (público
0,19079; privado 0,13528), e a V2 clássica (validação 0,5817). Não assume bug de
exportação. Os suplementares já mostraram que indicar falsificação pode coexistir
com máscaras completamente erradas. Não há leitura do teste local reservado nem
submissão automática ao Kaggle. Os suplementares são evidência de desenvolvimento
já inspecionada; não constituem teste independente para futuras decisões.

## Experimentos fixados antes da execução

1. **Paridade em três pontos:** previsões V1 antigas → pacote exato no cluster →
   pacote exato no Kaggle, em 32 imagens fixas da validação, 16 por classe. Sem
   treinamento. Comparação de decisão, instâncias e IoU da união. O IoU das
   imagens com alguma previsão aparece separado, para não diluir divergências
   com autênticas vazias. Máscaras idênticas com instâncias em outra ordem ou
   formatação JSON diferente contam como iguais. Não mede acurácia científica.
2. **Dez ablações por backbone:** duas vistas (figura inteira e painéis nativos)
   × cinco pós-processamentos. CNN/ViT/DINO usam exatamente os pesos existentes.
   Vistas usam o mesmo agrupamento de saída por painel, isolando a entrada da
   rede do agrupamento. Não se compara essa nota diretamente com o antigo
   pós-processamento global como se apenas uma variável tivesse mudado.
3. **Um novo treino CNN**, opcional no wrapper, ativado por padrão nesta rodada
   autorizada: ResNet34 + decoder U-Net existente, entrada 512, ImageNet; até
   20 épocas, paciência 5, lote 2 com acumulação 8, AdamW encoder 1e-4/decoder
   3e-4, weight decay 1e-4. Usa as aumentações V2 (cópias parciais, doadores
   autênticos do treino, repetição legítima de texto/escalas) e probabilidade
   0,5 de recortar um painel nativo. Escolha por layout e área, independente
   da máscara; imagem e anotação sofrem exatamente o mesmo recorte. Um painel
   sem falsificação é um negativo legítimo. Sem proposta válida, mantém figura
   inteira. Validação/seleção de checkpoint conserva o protocolo global antigo,
   usando S oficial; a avaliação posterior compara ambas as vistas. Este piloto
   altera aumentação, recortes e orçamento, portanto não isola causalmente cada
   um deles. Não é alegada generalização fora da distribuição antes dos resultados.
4. **LeJEPA como recuperação de pares:** compara o ResNet18 ImageNet e o LeJEPA
   já treinado, sem novo SSL. Amostra fixa por hash de até 64 casos falsificados
   da validação, um por grupo. Descritores globais dos painéis propostos, cosseno,
   recall/hit @1 e @4. GT só define positivos para avaliação: dois painéis
   contendo, cada um, pelo menos 5% e 16 pixels de uma mesma instância anotada.
   As consultas e o número de figuras elegíveis são reportados: cópias dentro
   de um único painel não entram nesse proxy. Não é segmentação nem S e não
   seleciona pesos ou hiperparâmetros. Nenhuma promessa de isotropia ou OOD.

Os cinco pós-processamentos por vista são:

| Nome | Mecanismo | Limiar |
|---|---|---:|
| neural_text | Somente máscara neural, com exclusão final de texto | 0,8 |
| neural_no_text | Mesmo mapa, sem exclusão final de texto | 0,8 |
| hybrid_hard | Geometria verificada + veto neural nos dois extremos | 0,8 |
| hybrid_hard_t05 | Mesmo mecanismo, âncora do limiar usado na V1 | 0,5 |
| hybrid_advisory | Geometria preservada, rede só permite crescimento local | 0,8 |

Área mínima relativa 0,001, mínimo 16 pixels, máximo 16 instâncias. Sem fallback
neural em híbridos. Crescimento local existente de 8 pixels; em advisory a rede
não elimina a correspondência. Isso é apoio não obrigatório, não uma nova regra
probabilística treinada. A ablação de texto só altera a exclusão na máscara final;
o filtro de texto durante extração SIFT continua fixo. Não recupera keypoints
excluídos anteriormente. O estudo mede a fração da GT coberta pelas caixas de
texto e não atribui automaticamente toda perda de localização a esse filtro.

Saídas por variante: S oficial, TP/FP/FN/TN, FPR quando existem autênticas, recall,
oF1 nas falsas, Dice da união, recall de pixels, quantidade de instâncias, fator
de penalidade por excesso, casos detectados com interseção zero, veto neural e
fração da GT excluída como texto. Galerias mostram os primeiros dois exemplos
falsificados do manifesto; não escolhem visualmente só sucessos. Não há seleção
automática de vencedor ou alteração do pacote de submissão.

## Executar no cluster

```bash
cd ~/T3-MC919
git pull --ff-only
export DATA_ROOT="$PWD/data/raw"
export PARTITION=a5000
bash slurm/submit_mask_study.sh
```

O wrapper usa conta recod e cinco jobs **sequenciais**: GPU diagnóstico (até
1h30), CPU análise (até 3h), GPU treino CNN (até 4h), GPU inferência CNN nova
(até 1h30), CPU comparação (até 3h). Cada job pede 4 CPUs/16 GiB; só jobs GPU
pedem uma GPU. Sem exclusividade e sem grades/arrays. Limites de tempo são tetos,
não estimativas de duração. Não usa H100. Para executar só investigação inicial:

```bash
RUN_MASK_TRAINING=0 bash slurm/submit_mask_study.sh
```

O arquivo exato V1 esperado é `outputs/kaggle/hybrid_v1.zip`. Pode apontar o
diretório extraído da MESMA versão do Dataset Kaggle:

```bash
export PARITY_PACKAGE=/caminho/para/o/pacote/original
bash slurm/submit_mask_study.sh
```

Não reexporte com outros pesos para investigar a submissão anterior. Sem esse
arquivo, o wrapper anuncia `PARITY PENDING` e prossegue com as máscaras; a
paridade fica explicitamente pendente. `RUN_PARITY=1` exige o pacote e falha
antes da submissão se ele não existir. Pesos ImageNet CNN são pré-carregados no
headnode; os jobs ficam offline. Não rode treino no headnode.

O teste de pares usa por padrão `outputs/lejepa_v1_retry1/best.pt`; ajuste
`LEJEPA_CHECKPOINT` se necessário. Os caches V2 existentes são validados e nunca
reescritos. O estudo guarda mapas full/panel comprimidos em seu próprio
diretório, aumentando o uso de disco; o cálculo dos mapas de painel antigos é
reaproveitado. Não altere os arquivos V2 selados enquanto jobs estiverem rodando.

## Etapa Kaggle da paridade

Quando o primeiro job terminar, baixe do cluster
`outputs/parity_v1_cluster.zip` (imagens fixas, previsões anteriores e previsões
do pacote no cluster). Suba-o como um Dataset privado no Kaggle. Use o notebook
`notebooks/kaggle_parity.ipynb`, anexando somente esse Dataset e a MESMA versão
original do Dataset do modelo V1. GPU ligada, internet desligada. Não anexe os
dados oficiais da competição e não submeta esse notebook como competição.

Baixe `parity_kaggle.json`, `parity_cluster_vs_kaggle.json`,
`parity_kaggle.provenance.json` e, se houver divergências, `parity_kaggle.csv`.
Coloque-os em `results/mask_study_v1/kaggle_parity/`. A primeira comparação é
contra a execução original; a segunda isola o mesmo pacote entre ambientes.
O ZIP precisa ser transferido, pois está corretamente no gitignore.

## Resultados e retomada

```bash
squeue -u "$USER"
sacct -X -S today --format=JobID,JobName%30,State,Elapsed,ExitCode
```

Mapas ficam em `outputs/mask_study_v1/probabilities/`; os relatórios, galerias e
tabelas em `outputs/mask_study_v1/analysis/`. As comparações inicial e pós-treino
têm nomes diferentes. O coletor copia automaticamente arquivos pequenos para
`results/mask_study_v1/`, incluindo treino, teste de pares e paridade disponível.
Nunca copia pesos, NPZ ou imagens brutas. Essa pasta não é ignorada pelo Git.

Depois de todos os jobs terminarem:

```bash
.venv/bin/python scripts/collect_mask_study.py
sacct -X -S today --format=JobID,JobName%30,NodeList%20,State,Elapsed,ExitCode \
  > results/mask_study_v1/jobs.txt
git add results/mask_study_v1
git commit -m "Adiciona investigacao das mascaras e treino CNN por paineis"
git push origin main
```

Cache de inferência retoma imagens seladas, verificação detecta arquivos
alterados e a análise reutiliza resultados completos. Para falha no treino,
preserve `best.pt` e `last.pt`, use `TRAIN_RESUME=.../last.pt` com
`slurm/train_v2_optional.sbatch`, e reenfileire somente os estágios seguintes.
O wrapper recusa novo treino sobre checkpoints existentes. O coletor também
pode ser executado após uma falha para trazer os resultados parciais e logs.

## Fundamentação e limites

U-Net (Ronneberger et al., MICCAI 2015,
https://arxiv.org/abs/1505.04597) fundamenta a arquitetura de localização e o uso
de aumentação em imagens biomédicas. A mistura específica 50/50 e os limiares
são hipóteses operacionais deste experimento, não recomendações universais do
paper. LeJEPA (Balestriero e LeCun, https://arxiv.org/abs/2511.08544) fundamenta
o aprendizado de representações; recuperação de pares científicos é a hipótese
downstream que estamos testando. Nenhum dos papers garante bom desempenho
neste conjunto ou elimina a necessidade de localizar e agrupar instâncias.

## Resultado da paridade V1 recebida do Kaggle

Foram recebidos os quatro arquivos em `results/mask_study_v1/kaggle_parity/`.
O CSV tem 32 IDs únicos e seu SHA256 coincide com os dois relatórios. A
reconstrução do lote fixo a partir de `splits/val.csv` e das previsões originais
reproduziu exatamente o hash da referência: o mapeamento de aliases foi
verificado antes de qualquer análise com anotações. Pacote e checkpoint são
os informados na submissão anterior; a execução usa T4, Torch 2.11/cu130 e
timm 1.0.31. Não houve novo treinamento ou seleção de parâmetros.

| Comparação | Mudanças de decisão | Mudanças na quantidade de instâncias | IoU médio nas 14 imagens com previsão |
|---|---:|---:|---:|
| Previsão original × Kaggle | 0/32 | 0/32 | 0,996983 |
| Pacote no cluster × Kaggle | 0/32 | 0/32 | 0,995240 |

Há 18 previsões vazias, que foram excluídas desse IoU médio para não inflá-lo.
As máscaras são exatamente iguais em 20/32 e 19/32 imagens, respectivamente;
`all_exact=false` não implica um problema relevante. Entre original e Kaggle,
só 87 pixels da união das máscaras mudaram no lote inteiro. O menor IoU é
0,98005: nessa imagem, apenas oito pixels mudaram. Não foi isolado se as
pequenas diferenças vêm de kernels GPU, bibliotecas ou outra fonte numérica.

O script `scripts/analyze_parity_results.py` também reavaliou **somente essas
32 imagens da validação** com suas anotações, como diagnóstico separado dos
relatórios originais sem rótulos. S oficial: 0,7160982069 nas previsões antigas
e 0,7161519068 nas previsões Kaggle; diferença +0,0000536999. As métricas de
classificação são idênticas: TN=15, FP=1, FN=3, TP=13. Esses valores são do lote
balanceado, não da validação inteira nem do teste oculto.

A comparação original foi reconstruída independentemente com os RLEs. Para
a comparação com a execução empacotada no cluster, foi conferida a coerência
do relatório; o CSV bruto do cluster não foi fornecido nessa entrega.

Conclusão operacional: a evidência não sustenta exportação ou ambiente como
explicação da queda grande na leaderboard. O teste é limitado a 32 imagens e
não prova identidade no conjunto oculto inteiro. A prioridade passa a ser
generalização, máscaras e apoio neural, já cobertos pelos jobs em andamento.
Não repetir paridade ou ajustar modelos enquanto essa rodada ainda executa.

Artefatos derivados: `results/mask_study_v1/parity_audit/summary.json`,
`per_image.csv`, mapeamento dos aliases e duas galerias de diferenças. Para
reproduzir com os dados no cluster, use outro diretório de saída:

```bash
.venv/bin/python scripts/analyze_parity_results.py \
  --data-root data/raw --score-validation \
  --output outputs/parity_audit_reproduced
```

## Resultados da rodada completa, recebidos em 01/12/2026

Os cinco jobs 199072–199076 concluíram com estado COMPLETED e ExitCode 0:0,
sequencialmente na RTX A5000. A cadeia levou 4h06min11s de execução somada;
os jobs com GPU somaram 3h40min50s. O treino CNN completou 20 épocas em
3h07min23s de loop (3h09min20s de job), sem retomada, com melhor checkpoint
na época 20. O hash desse checkpoint confere com o cache de validação do
treino e com os três conjuntos do estudo; é diferente dos pesos antigos.

O script `scripts/review_mask_study_results.py` conferiu os hashes dos 12 pares
de relatórios e recalculou seus agregados a partir de 32.720 linhas individuais
(120 resumos: 10 variantes × 4 modelos × 3 conjuntos). Não executa inferência,
treino nem lê o teste reservado. Derivados ficam em `results/mask_study_v1/review/`.

| Método | S validação | S suplementares | FP nos 8 controles autênticos |
|---|---:|---:|---:|
| Híbrido V1, referência anterior | 0,608721 | Não avaliado neste protocolo | Não avaliado neste protocolo |
| Geométrico V2, referência anterior | 0,581658 | 0,229984 | 0 |
| CNN antiga, neural por painel | 0,560101 | 0,005389 | 3 |
| CNN nova, neural por painel | 0,563321 | 0,005602 | 2 |
| ViT, neural por painel | 0,574410 | 0,013223 | 7 |
| DINO, híbrido por painel com veto | 0,485206 | 0,014731 | 0 |
| ViT, figura inteira, geometria sem veto | 0,587654 | 0,230104 | 0 |

Não comparar as colunas de S diretamente como estimativas do mesmo domínio:
a validação tem 355 autênticas/411 falsas; todos os 44 suplementares são falsos.
A média oficial somente nas falsas do geométrico é 0,251946 na validação e
0,229984 nos suplementares. Na CNN nova por painel, cai de 0,315094 para
0,005602. O colapso neural de localização é muito maior que a mudança na
média das falsas do ramo geométrico.

### O que as ablações sustentam

- **Veto neural:** na CNN por painel, retirar o veto aumenta S de 0,474500 para
  0,586445 na validação e de 0,000026 para 0,230252 nos suplementares. A
  geometria deixa de depender da ativação de uma rede pouco robusta. O resultado
  recuperado é quase todo do ramo geométrico; advisory não cria novas hipóteses
  distantes. Mudar o limiar do veto de 0,8 para 0,5 melhora alguns resultados,
  especialmente DINO, mas não resolve a localização no domínio suplementar.
- **Apoio neural marginal:** CNN antiga e nova em advisory por painel diferem
  só +0,000016 na validação. As quatro redes convergem para aproximadamente
  0,23 nos suplementares nesse modo. O geométrico de referência usa área mínima
  0,0001, enquanto este estudo usa 0,001: não atribuir toda diferença para ele
  exclusivamente ao refinamento neural.
- **CNN nova:** melhora +0,003220 na validação por painel, com IC95% descritivo
  por grupo [-0,012967; 0,019156]. TP passa de 295 para 300 e FP de 55 para 53;
  oF1 nas falsas muda pouco, 0,313960 para 0,315094. Nos suplementares,
  18 das 28 figuras sinalizadas continuam sem qualquer interseção com a GT,
  e o Dice da união é apenas 0,016638. Na vista global, S aumenta +0,017462,
  mas o IC descritivo [-0,000687; 0,035879] também inclui zero e a maior parte
  do ganho vem de 12 falsos positivos a menos. O experimento combina novas
  aumentações, recortes e outro orçamento: não isola o efeito de cada um.
- **Texto:** retirar a exclusão final muda pouco a CNN nova: validação
  0,563321 → 0,563432; suplementares 0,005602 → 0,006030. A exclusão cobre,
  em média por figura falsa, 1,08% da GT da validação e 4,52% da suplementar;
  pode atingir muito alguns casos, incluindo um suplementar com 100%. O filtro
  de texto na extração SIFT não foi ablado: essa conclusão vale para a saída.
- **Vistas:** painéis ajudam algumas configurações, mas não restauram a
  localização. CNN nova, por exemplo, tem S suplementar 0,002766 na figura
  inteira e 0,005602 por painel; ambos são muito baixos. Nos controles
  autênticos, os resultados dependem bastante da vista; apenas oito figuras
  não estimam o FPR do teste oculto.

O `training_summary.best_S=0,467944` é a seleção com limiar 0,5 e componentes
conexos. O estudo de máscaras usa limiar 0,8 e agrupamento por painel, chegando
a 0,563321. São protocolos distintos. A melhor época foi a última, sem parada
precoce: não foi demonstrada convergência, nem que mais épocas resolveriam a
generalização. O maior S exploratório novo, 0,587654, não ultrapassa a média
da V1 (0,608721); a diferença tem IC descritivo [-0,042342; 0,001602]. Todos
esses intervalos reamostram grupos, não sementes de treino, e não são ajustados
pela inspeção de múltiplas variantes.

### LeJEPA em pares reais de painéis

Das 64 figuras falsas amostradas, 52 não tiveram painéis separados pelo
propositor; 12 tiveram propostas e 10 produziram pares positivos pelo critério
pré-definido. São 39 consultas em só 10 figuras, não 39 observações independentes.
Isso não mede recall do detector de painéis: muitas cópias podem ser internas
à mesma imagem/painel e ficam fora desse proxy.

| Ranking | Recall@1 | Recall@4 | Hit@4 |
|---|---:|---:|---:|
| ImageNet genérico | 12,82% | 39,74% | 51,28% |
| LeJEPA adaptado | 8,97% | 42,31% | 51,28% |
| Ranking aleatório, expectativa nos mesmos candidatos | 12,59% | 43,51% | 53,36% |

A expectativa aleatória é analítica, condicionada ao número de painéis e
positivos de cada consulta. O ganho de Recall@4 é +2,56 pontos percentuais,
IC95% descritivo por figura [-4,55; 10,98]; Recall@1 cai 3,85 pontos,
IC [-12,16; 4,55]. Não há ganho consistente nem separação convincente dessa
referência aleatória neste piloto. Isso não refuta LeJEPA em geral; rejeita a
alegação de que o encoder global atual já melhorou a recuperação de cópias.
O teste anterior de vistas da mesma imagem (85,16% → 90,63%) era outro proxy.

### Direção sugerida

Manter V1 como referência e o geométrico V2 como componente, sem promover a
CNN nova ou o ranking LeJEPA a solução final. Priorizar uma auditoria do teto
geométrico: correspondências corretas ausentes, máscaras incompletas, hipóteses
espúrias e instâncias repetidas precisam ser contadas separadamente.

O próximo piloto deve avaliar correspondências locais densas dentro e entre
painéis, com fallback para figura inteira, verificação geométrica/fotométrica
e máscaras derivadas das correspondências. Uma opção clássica fundamentada é
PatchMatch com Zernike ou SIFT denso, descrita com implementação pública em
[Ehret, IPOL 2018](https://www.ipol.im/pub/art/2018/213/). Se houver cobertura
útil, refinar e deduplicar hipóteses preservando origem/destino de cada operação
na mesma instância. Começar com um piloto pequeno em CPU, antes de novo treino
longo. Essa é uma hipótese a testar, sem garantia de ganho no Kaggle.

Para um modelo aprendido posterior, priorizar correspondência/correlação
explícita e localização: [BusterNet, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Rex_Yue_Wu_BusterNet_Detecting_Copy-Move_ECCV_2018_paper.pdf)
é uma referência para combinar similaridade e indícios de manipulação. A
validação precisa também separar modalidades/composições e, quando houver
metadados confiáveis, origens/artigos. Os suplementares já orientaram nossas
hipóteses e são desenvolvimento; o teste local continua reservado.
