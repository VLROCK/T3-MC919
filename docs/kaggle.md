# Rodar o híbrido no Kaggle

A competição exige submissão por **Notebook**, internet desligada, execução de até quatro horas em CPU ou GPU e saída `submission.csv` ou `submission.parquet`. Ela já encerrou. Confirme na sua conta se **Late Submission** está habilitado antes de esperar uma pontuação; a existência do texto desse botão em páginas de pesquisa não confirma disponibilidade. Executar o notebook interativo sobre as imagens públicas não equivale ao teste oculto.

Fonte: [página oficial](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/overview).

## Exportar no cluster

Use o ambiente do treinamento e o checkpoint que permanece no cluster. A exportação só verifica metadados e copia arquivos, sem reservar GPU, executar inferência ou consumir o teste local:

```bash
cd ~/T3-MC919
.venv/bin/python scripts/export_kaggle.py \
  --calibrated outputs/pipeline_v1/calibration/calibrated.json \
  --checkpoint outputs/pipeline_v1/dino/best.pt \
  --val-csv splits/val.csv \
  --output outputs/kaggle/hybrid_v1.zip
```

O exportador verifica a calibração, SHA do checkpoint, CSV de validação e fontes registradas nos caches. Exporta a variante selecionada sem alterar seus parâmetros. O pacote contém código, checkpoint, métrica oficial, configuração e um wheel Python puro do `timm==1.0.31`, baixado no nó com internet. Não contém imagens, máscaras, partições, credenciais, ambientes virtuais ou caches. Somente o backend RootSIFT avaliado nesta rodada é suportado; não há conversão silenciosa de LightGlue. Exportações não sobrescrevem pacotes existentes.

O ZIP e os checkpoints permanecem ignorados pelo Git. Não envie os pesos com `git add -f`. Não é necessário treinar novamente nem enviar o corpus de pré-treinamento DINO: `best.pt` contém o estado completo da rede.

Para trazer o ZIP ao Windows por salto SSH, no PowerShell:

```powershell
scp -J victor.roquetto@ssh.recod.ic.unicamp.br victor.roquetto@headnode:~/T3-MC919/outputs/kaggle/hybrid_v1.zip "$env:USERPROFILE\Downloads\"
```

Se o seu acesso ao headnode for diferente, use o explorador remoto do VS Code para baixar esse mesmo arquivo.

## Preparar e submeter o notebook

1. Em [Kaggle Datasets](https://www.kaggle.com/datasets), crie um Dataset **privado** e envie `hybrid_v1.zip`. O notebook aceita o ZIP ou seu conteúdo automaticamente extraído pelo Kaggle.
2. Na aba **Code** da competição, crie/importe [notebooks/kaggle_submission.ipynb](../notebooks/kaggle_submission.ipynb).
3. Em **Add Input**, anexe os dados oficiais da competição e seu Dataset privado. Anexe somente uma versão do nosso pacote.
4. Selecione uma GPU disponível. O código usa apenas uma GPU; duas T4 não proporcionam paralelismo automático. Deixe **Internet Off**.
5. Execute as células. Os hashes são conferidos antes de instalar o wheel local. O checkpoint é carregado sem baixar pesos. O runner descobre os IDs e imagens no momento da execução, verifica a correspondência com `sample_submission.csv` se fornecido e escreve `/kaggle/working/submission.csv`.
6. Use **Save Version → Save & Run All**. Depois da versão concluída, use **Submit to Competition**, caso esteja habilitado. A submissão de uma competição de código reexecuta o notebook; não substitua esse fluxo por upload manual do CSV gerado com as poucas imagens públicas.

O ambiente Kaggle fornece PyTorch/Torchvision e as bibliotecas científicas. O pacote acrescenta o timm exato, sem substituir CUDA/PyTorch ou baixar vários GiB de wheels. As versões reais são registradas em `submission.provenance.json`; diferenças de ambiente e hardware podem alterar resultados. Se houver incompatibilidade, preserve o erro e ajuste o ambiente explicitamente: o notebook não muda modelo, backbone ou limiares para contornar falhas.

Não há validação prévia com nosso checkpoint real no Kaggle nesta máquina: os pesos ainda estão no cluster. Os testes locais cobrem exportação, integridade e inventário de IDs; o primeiro Save & Run All é a verificação efetiva no ambiente Kaggle. Tempo de inferência no teste oculto ainda não foi medido. O runner interrompe após aproximadamente 3h50m sem emitir um CSV parcial.

Se **Late Submission** continuar indisponível mesmo autenticado, você ainda pode executar o modelo no Kaggle, mas não obter o escore oculto por esse caminho. Nesse caso, os resultados disponíveis para comparação serão nosso teste local congelado e o diagnóstico suplementar, respeitando seus protocolos.
