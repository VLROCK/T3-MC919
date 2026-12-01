# V3.1: correção controlada da seleção de correspondências

Esta rodada reutiliza os detectores e layouts da V3 e altera apenas o matching.
V1/V2/V3, checkpoints, caches e relatórios anteriores permanecem preservados.
Não há treinamento, nova inferência YOLO nem alocação de GPU.

O diagnóstico anterior encontrou 739/766 imagens no limite de 32 mil candidatos.
Em três falhas selecionadas, restringir o G2NN aos cinco primeiros vizinhos dos
mesmos resultados FLANN recuperou ajustes geométricos antes rejeitados. Isso
motiva a correção; não demonstra que ela supera o benchmark nem prevê o Kaggle.

## Comparações fixas

| Variante | Mudança |
|---|---|
| `k5_only` | Controle: comportamento geométrico da V3 com cinco vizinhos, mantendo a política original de candidatos. |
| `selective` | Cinco vizinhos; âncora G2NN escolhida antes da exclusão espacial; candidatos ordenados por razão de distância ao vizinho que comprova a quebra; orçamento distribuído entre pares de células espaciais. |
| `local_support` | `selective`, mas sem exigir 20% de inliers antes do agrupamento global. Mantém suporte absoluto por modalidade/proxy, limites de transformação e reprojeção. Exige razão >=0,20 no reajuste e entre os candidatos originais dentro das duas janelas locais; prioriza grupos com mais suporte quando há limite de registros. |
| `selective_no_merge` | Mesma geometria de `selective`, sem consolidar instâncias, para medir fragmentação. |

SIFT permanece com contraste 0,001, ampliação até 4×, teto de 24 mil pontos,
4.096 px/12 MP de trabalho e coordenadas originais. G2NN usa alpha 0,7 e cinco
vizinhos. O limite continua 32 mil pares. O orçamento novo faz rodízio entre
pares de células de uma grade 8×8, priorizando qualidade dentro de cada par;
não corta pela ordem de resposta/índice dos pontos. RANSAC mantém tolerância de
2 px originais, 3.000 iterações, confiança 0,995, escala 0,25–4 e reflexão.

As quatro variantes são comparadas no mesmo manifesto de validação. A seleção
usa somente o S oficial dessa validação, com desempate pela ordem da tabela.
Supplemental e os oito controles negativos continuam diagnósticos separados.
Nem sua pontuação nem sua inspeção automática selecionam a variante. Intervalos
de bootstrap por grupo são descritivos, pois a validação vem sendo reutilizada.
O teste canônico permanece fechado.

## Piloto antes da avaliação maior

O primeiro job constrói 12 figuras de engenharia com 24 doadores autênticos de
grupos distintos, todos do treino canônico, escolhidos por hash e seed 2026.
São seis cópias conhecidas e seis controles usando outro doador no destino.
Inclui translação, reflexão, rotação de 90° e escala 0,75. O canvas é 512²,
o trecho tem 128² e o teto do piloto é 6 mil pontos para limitar custo.
Nenhuma máscara real de fraude ou imagem da validação/teste entra nesse piloto.

A condição mecânica para continuar é `k5_only` recuperar pelo menos uma cópia
sintética com oF1 >=0,10. Uma falha interrompe a cadeia antes do array; não
dispara tentativas de hiperparâmetros. Passar só confirma que o fluxo funciona,
não certifica generalização ou taxa aceitável de falsos positivos.

## Rodar no cluster

Use o clone e ambiente que já rodaram a V3:

```bash
cd ~/T3-MC919
git pull --ff-only
source .venv/bin/activate
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v31.sh
```

O script espera `outputs/matching_v3/` completo, incluindo `layouts/` e os
diagnósticos em `controls/`. Ter apenas os relatórios coletados em `results/`
não basta para refazer o matching com exclusão de painéis/texto. Caso tenha
usado outro diretório na V3, informe-o explicitamente:

```bash
SOURCE_V3_OUT=/caminho/outputs/matching_v3 \
PARTITION=a5000 ACCOUNT=recod bash slurm/submit_v31.sh
```

Não é necessário reinstalar dependências nem baixar pesos. O preflight confere
hashes, IDs, configurações e proveniência dos layouts; não carrega os pesos.
Cada shard verifica os arquivos reais apenas das suas imagens. O diretório novo
é `outputs/matching_v31/`, com relatórios coletados em `results/matching_v31/`.

A cadeia é piloto CPU → array de matching CPU → análise/coleta CPU. O array tem
sete tarefas e concorrência **1**. Cada job pede quatro CPUs/16 GiB, sem GPU e
sem exclusividade; o piloto tem limite de uma hora e os demais, quatro horas
por tarefa. Esses são limites, não estimativas de duração. Os recursos são
liberados quando cada tarefa termina. Logs usam `logs/t3-v31-*.out`.

```bash
squeue -u "$USER"
sacct -j ID_PILOT,ID_MATCH,ID_ANALYZE \
  --format=JobID,JobName%24,State,Elapsed,ExitCode
```

## O que será produzido

- `summary.csv/json`: S oficial, detecção, FPR, oF1, Dice da união e quantidades de instâncias.
- `matching_funnel.csv`: candidatos, limites atingidos e registros aceitos por política.
- `ransac_fits.csv`: tamanho do problema, inliers, razão, grupos e motivo de rejeição de cada ajuste.
- `paired_comparisons.csv`: comparação pareada com V3 e, quando compatível, ViT + geometria sem veto.
- `gallery/`: máscaras reais e preditas das falhas representativas.
- `pilot/`: protocolo, doadores e resultados da fixture; imagens/NPZ do piloto ficam fora do Git.

Após concluir os jobs, a coleta é automática. Para reenviar os relatórios:

```bash
cd ~/T3-MC919
.venv/bin/python scripts/collect_v31_results.py &&
.venv/bin/python -c 'import json; assert json.load(open("results/matching_v31/collection.json"))["complete"], "Analise incompleta: confira os logs"' &&
git add results/matching_v31 &&
git commit -m "Resultados do matching V3.1" &&
git push
```

Registros íntegros de matching são retomados. Mudança de código/configuração,
ambiente ou cache de origem exige outro diretório de saída; nada é sobrescrito
para esconder divergências. A rodada não exporta nem submete automaticamente
um modelo ao Kaggle. O candidato precisa ser avaliado antes dessa decisão.

## Verificação local

Passaram 46 testes novos e de regressão relacionados, incluindo equivalência do
controle com a geometria antiga, orçamento espacial, suporte local com
distratores, preservação das duas extremidades, integridade/retomada dos caches,
rejeição do teste e simulação da cadeia SLURM. O piloto real com os 24 doadores
do treino também passou. Ambiente e hashes estão em
`docs/matching_v31_validation.json`. Seus números sintéticos não estimam o S
da validação, do supplemental ou do Kaggle.
