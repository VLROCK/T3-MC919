# Protocolo experimental e fundamentação

Este documento descreve as implementações e as hipóteses que serão avaliadas. Ele não apresenta resultados no dataset real. Os arquivos em `configs/` são a fonte executável dos parâmetros; os valores iniciais são escolhas experimentais do grupo, e não parâmetros considerados ótimos pelos artigos citados.

## 1. Dados, divisão e análise exploratória

A primeira versão utiliza somente `train_images/` e `train_masks/` da competição Recod.ai/LUC. A divisão é estratificada pela classe da imagem, com proporções alvo de 70% para treino, 15% para validação e 15% para teste, usando a semente `42`.

Todas as imagens do mesmo `case_id` e todas as duplicatas exatas dos pixels RGB permanecem juntas. O identificador de caso é obtido de `case_mapping.csv`, quando fornecido, ou do nome do arquivo sem extensão. A equivalência entre o nome do arquivo e o identificador real do caso deve ser conferida na aquisição dos dados. As partições são salvas em CSV e não são substituídas silenciosamente. A indivisibilidade dos grupos pode causar pequenos desvios das proporções alvo; as contagens efetivas ficam registradas em `split_metadata.json`.

O conjunto suplementar fica fora desta primeira versão. As imagens de teste não rotuladas do Kaggle não participam da divisão local. A inspeção visual e as estatísticas detalhadas da análise exploratória usam somente o treino; o resumo das divisões registra as contagens por classe e partição.

A análise exploratória apresenta dimensões e proporções das imagens, número de instâncias, áreas relativas e efeitos da redução de resolução. Instâncias anotadas e componentes conexos são contados separadamente: uma máscara anotada pode ter mais de uma parte desconectada. A galeria combina uma seleção aleatória reproduzível com exemplos de regiões pequenas e múltiplas. Figuras compostas, texturas legítimas, rotação e espelhamento são itens de inspeção; não são tratados como rótulos de transformação conhecidos quando o dataset não fornece essa informação.

## 2. Avaliação com a métrica oficial

O código de [RecodAI F1](https://www.kaggle.com/code/metric/recodai-f1) está preservado em `vendor/metric/recodai_f1.py`. Sua versão e seus hashes constam em `vendor/metric/provenance.json`. O código oficial fornece o RLE e o cálculo de oF1; o projeto não utiliza uma aproximação alternativa para selecionar modelos. As máscaras previstas são avaliadas na resolução original da imagem.

O critério principal é o escore oficial **S**. Também são registrados:

- Acurácia, precisão, revocação, F1 e matriz de confusão da detecção por imagem.
- Taxa de falsos positivos nas imagens autênticas.
- oF1 médio das forjadas detectadas, conforme exigido pelo enunciado.
- oF1 médio de todas as forjadas, incluindo as perdidas, para contextualizar a medida condicional anterior.
- Tempo de inferência e informações do ambiente de execução.

O baseline que prevê `authentic` para todas as imagens tem S igual à proporção de imagens autênticas da partição avaliada. Os números de leaderboard não substituem esse cálculo local. Arquiteturas, limiares e pós-processamento são escolhidos na validação. O teste local é reservado para uma avaliação final dos artefatos congelados.

## 3. Baselines clássicos

### ORB

O trabalho de Rublee, Rabaud, Konolige e Bradski fundamenta o uso de pontos orientados e descritores binários eficientes: [ORB: An Efficient Alternative to SIFT or SURF, ICCV 2011](https://dev.ipol.im/~reyotero/bib/bib_all/2011_Rublee_Rabaud_ORB_alternative_to_sift_surf_willGarag_ICCV.pdf), DOI `10.1109/ICCV.2011.6126544`. Esse artigo fundamenta a extração e a correspondência de características, sem validar todo o detector de fraude implementado aqui.

| Parâmetro | Valor inicial |
|---|---|
| Maior lado da imagem de trabalho | 1.024 px, preservando a proporção |
| Número máximo de pontos | 5.000 |
| Fator da pirâmide / número de níveis | 1,2 / 8 |
| Tamanho do patch / margem das bordas | 31 / 31 px |
| Limiar FAST | 10 |
| Distância | Hamming, com máximo de 64 |
| Teste de razão | 0,80 |

O aumento do número de pontos e o limiar FAST menor são hipóteses para imagens com detalhes pequenos e pouco contraste. Seu custo e seus falsos positivos serão medidos na validação.

### SIFT

Amerini et al. estudam correspondência SIFT, agrupamento e recuperação da transformação em copy-move: [A SIFT-Based Forensic Method for Copy–Move Attack Detection and Transformation Recovery, IEEE TIFS 6(3), 2011, pp. 1099–1110](https://iris.uniroma1.it/handle/11573/1325019), DOI `10.1109/TIFS.2011.2129512`. A implementação deste projeto adapta esse princípio; não reproduz integralmente o código ou todos os detalhes experimentais do artigo.

| Parâmetro | Valor inicial |
|---|---|
| Maior lado da imagem de trabalho | 1.024 px |
| Número máximo de pontos | 5.000 |
| Camadas por oitava | 3 |
| Limiar de contraste | 0,02 |
| Limiar de borda / sigma | 10 / 1,6 |
| Distância / teste de razão | L2 / 0,75 |

### Geometria e máscaras compartilhadas por ORB e SIFT

O próprio ponto e os vizinhos espacialmente próximos são excluídos **antes** da escolha dos dois melhores vizinhos do teste de razão. A distância mínima é o máximo entre 16 px e 1% da diagonal da imagem de trabalho. O agrupamento inicial usa DBSCAN com raio de 4% da diagonal e suporte mínimo de três pontos.

A verificação geométrica inicial utiliza RANSAC afim: tolerância de 3 px, até 2.000 iterações, confiança de 0,99, pelo menos oito inliers e proporção mínima de inliers de 0,5. Uma transformação de homografia também está disponível como variação de configuração. As máscaras são construídas a partir de envoltórias convexas locais e dilatação de raio 3 px, evitando uma envoltória única sobre toda a figura.

Reflexão não é uma invariância garantida dos descritores usados. O teste de razão convencional também pode descartar várias cópias igualmente parecidas. Esses comportamentos são limitações a investigar na análise de erros.

### Correspondência densa com DCT

O método é uma adaptação da família de correspondência por blocos descrita por Fridrich, Soukal e Lukáš em [Detection of Copy-Move Forgery in Digital Images, DFRWS 2003](https://ws.binghamton.edu/fridrich/Research/copymove.pdf).

| Parâmetro | Valor inicial |
|---|---|
| Maior lado da imagem de trabalho | 768 px |
| Bloco / passo | 16 × 16 / 4 px |
| Descritor | 15 coeficientes AC de baixa frequência, normalizados |
| Desvio-padrão mínimo do bloco | 2 na escala de intensidade 0–255 |
| Similaridade cosseno mínima | 0,98 |
| Célula de votação do deslocamento | 4 px |
| Suporte mínimo | 20 pares de blocos |

A busca de vizinhos tem limites explícitos e rejeita candidatos espacialmente próximos. A votação por deslocamento identifica grupos consistentes; suas máscaras resultam da união dos blocos correspondentes. Essa implementação é principalmente um baseline para duplicações por translação e não oferece invariância geral a rotações ou mudanças de escala. Nenhuma matriz densa com todas as distâncias entre todos os blocos é materializada.

A comparação entre essas famílias também é motivada por [Christlein et al., An Evaluation of Popular Copy-Move Forgery Detection Approaches, IEEE TIFS 7(6), 2012, pp. 1841–1854](https://arxiv.org/abs/1208.3665), DOI `10.1109/TIFS.2012.2218597`. O artigo fundamenta a avaliação de características em pipelines comuns e nos níveis de imagem e pixel. Seus resultados numéricos não são transferidos para as figuras biomédicas deste dataset.

## 4. Baseline CNN: U-Net com ResNet34

A CNN combina uma U-Net com encoder ResNet34 pré-treinado em ImageNet-1K e um decoder inicializado aleatoriamente. A arquitetura encoder/decoder fornece localização espacial, enquanto o encoder público permite transferência. A eficácia específica para copy-move será medida neste trabalho. A fundamentação vem de [Ronneberger et al., U-Net, MICCAI 2015](https://arxiv.org/abs/1505.04597), DOI `10.1007/978-3-319-24574-4_28`, e [He et al., Deep Residual Learning for Image Recognition, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).

A entrada é uma imagem completa em canvas 512 × 512, preservando a proporção com letterbox. Os pixels de padding são ignorados na perda. As imagens completas preservam o contexto de cópias distantes. Após converter os pixels para a escala 0–1, a CNN usa as médias RGB `[0.485, 0.456, 0.406]` e os desvios-padrão `[0.229, 0.224, 0.225]`, correspondentes aos pesos ImageNet utilizados.

O batch físico inicial é 2, com acumulação de oito passos, resultando em batch efetivo de 16. O treino utiliza AMP quando disponível, até 30 épocas e parada antecipada após oito épocas sem melhora de S na validação. O encoder fica congelado nas três primeiras épocas, com taxa de aprendizado de `1e-3` para o decoder. Depois, as taxas iniciais são `1e-4` no encoder e `3e-4` no decoder, com decaimento cosseno até `1e-6`. As estatísticas de BatchNorm do encoder ficam congeladas devido ao batch pequeno.

## 5. Baseline ViT com localização supervisionada

O mecanismo de localização segue o **decoder linear por token** investigado em [Strudel et al., Segmenter: Transformer for Semantic Segmentation, ICCV 2021, pp. 7262–7272](https://openaccess.thecvf.com/content/ICCV2021/html/Strudel_Segmenter_Transformer_for_Semantic_Segmentation_ICCV_2021_paper.html), DOI `10.1109/ICCV48922.2021.00717`; a [implementação original](https://github.com/rstrudel/segmenter) também está disponível. O artigo estuda tanto essa alternativa linear quanto um mask transformer. A alternativa linear fornece um primeiro baseline de localização com menor complexidade de decoder.

O backbone é `vit_small_patch16_224.augreg_in21k_ft_in1k`, disponibilizado pelo timm: dimensão de embedding 384, 12 blocos, seis cabeças de atenção e patches 16 × 16. Os pesos públicos foram pré-treinados em ImageNet-21K e ajustados em ImageNet-1K; não foram treinados por terceiros nos dados desta competição. O backbone ViT é fundamentado por [Dosovitskiy et al., An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale, ICLR 2021](https://arxiv.org/abs/2010.11929).

Na entrada 512 × 512, os patches formam uma malha de 32 × 32 tokens espaciais. O timm adapta os embeddings posicionais do checkpoint à nova malha. O token CLS é removido da saída espacial; cada token restante recebe uma projeção linear de 384 canais para um logit. Os logits são rearranjados em uma grade e interpolados para a resolução de entrada. Esse decoder é supervisionado pelas máscaras; a localização não é obtida simplesmente visualizando a atenção de um classificador.

**A normalização acompanha os pesos do backbone.** Para esse checkpoint ViT AugReg, após converter os pixels para 0–1, as médias e os desvios-padrão RGB são ambos `[0.5, 0.5, 0.5]`. Portanto, ele não usa as estatísticas ImageNet convencionais da CNN. Esses valores estão explícitos em `configs/vit.yaml` e são usados tanto no treino quanto na inferência.

O restante do protocolo de treino acompanha a CNN. Após o aquecimento, a taxa inicial de aprendizado do encoder ViT é `3e-5`, uma escolha conservadora para o fine-tuning; o decoder usa `3e-4`. A resolução dos tokens limita a representação de regiões e bordas pequenas, e o decoder linear não modela explicitamente pares de regiões copiadas. O projeto não afirma reproduzir todos os detalhes de treino e avaliação do Segmenter original.

**A comparação CNN/ViT envolve também pré-treinos diferentes:** a ResNet34 utiliza ImageNet-1K, enquanto o ViT escolhido utiliza ImageNet-21K seguido de ImageNet-1K. Assim, os resultados comparam esses dois baselines completos. Uma eventual diferença de desempenho não pode ser atribuída somente à arquitetura CNN ou Transformer. Isolar esse efeito exigiria um experimento adicional com condições de pré-treino comparáveis.

## 6. Perda, instâncias e calibração

O otimizador é AdamW com `weight_decay=1e-4`, fundamentado por [Loshchilov e Hutter, Decoupled Weight Decay Regularization, ICLR 2019](https://arxiv.org/abs/1711.05101). A perda é `0.5 × BCE + 0.5 × Dice`. O termo Dice atua apenas nas imagens com primeiro plano; a BCE também atua nas autênticas, penalizando falsos positivos. [Milletari et al., V-Net, 3DV 2016](https://arxiv.org/abs/1606.04797) fundamentam o uso de Dice em situações de desequilíbrio entre fundo e região. A combinação bidimensional e os coeficientes adotados aqui são escolhas experimentais.

Os aumentos de dados incluem flips, rotações múltiplas de 90° e brilho/contraste de até ±10%. As transformações geométricas são aplicadas conjuntamente às imagens e máscaras. O treino supervisiona a união das instâncias anotadas.

Na inferência neural, componentes com conectividade 8 ou a união de todos os componentes são duas políticas simples para converter o mapa binário em instâncias. Nenhuma delas resolve o agrupamento arbitrário de vários pares de cópias. Nos clássicos, a política `pair` reúne origem e destino por grupo de correspondência; `components` e `all` também estão disponíveis. A convenção das anotações deve ser inspecionada no treino, e a escolha dessas políticas deve usar a validação. Essa diferença entre os métodos precisa ser discutida com os resultados.

Os checkpoints são selecionados por S oficial com pós-processamento inicial fixo: limiar de probabilidade 0,5, área mínima relativa `1e-4` e agrupamento por componentes. Depois, a calibração usa somente os mapas `float32` da validação, compatíveis com a precisão utilizada na inferência, com a seguinte grade:

| Parâmetro | Valores |
|---|---|
| Limiar de probabilidade | 0,3; 0,4; 0,5; 0,6; 0,7 |
| Área mínima relativa | 0; `1e-4`; `5e-4`; `1e-3` |
| Agrupamento neural | `components`; `all` |

O cache e a calibração registram hashes do checkpoint e da validação. Os limites de componentes e de modelos geométricos são parâmetros explícitos de engenharia para controlar memória e tempo. Os limiares finais escolhidos serão reportados, junto à discussão do risco de sobreajuste à validação.

As grades de hiperparâmetros clássicos do plano podem ser investigadas alterando os YAMLs e usando diretórios separados para cada execução. Elas não são disparadas automaticamente no cluster. O pipeline inicial executa uma configuração de cada método para medir o custo antes de ampliar o orçamento.

## 7. Recursos e limites desta entrega

Os scripts SLURM usam a conta `recod` e a partição `l40s`, com até uma GPU, quatro CPUs, 16 GB de RAM e seis horas por tarefa de treino. O array de CNN/ViT tem concorrência máxima igual a um. A preparação dos dados, a EDA, os clássicos e a calibração não solicitam GPU. A calibração dos dois modelos ocorre em um job posterior, com limite de duas horas, após o término de todo o array neural; assim, a busca em mapas já salvos não mantém uma GPU reservada. O padrão do treino é de dois workers de dados, reservando as CPUs restantes ao processo principal; as bibliotecas dos workers são limitadas a uma thread.

Os pesos públicos são baixados antes dos jobs. Os checkpoints completos permitem inferência e retomada sem internet. Os históricos registram tempo de época, uso de memória GPU e ambiente de execução.

Esta implementação inicial ainda não contém treinamentos completos ou escores no dataset real: o acesso autenticado e os dados serão configurados na execução. As etapas posteriores incluem ablações, definição da proposta final, avaliação única no teste local e submissão ao Kaggle com os mesmos pesos e pós-processamento avaliados.
