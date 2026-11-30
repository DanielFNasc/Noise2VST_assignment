# Experimentos de troca de módulos (Noise2VST)

O código dos autores em `src/` não foi alterado. Tudo o que é novo está em `experiments/`.

## Como executar (Colab com GPU)

Abrir `experiments/experimentos.ipynb`, ou, na raiz do repositório:

    python experiments/evaluate.py --grupo teste        # verifica o código
    python experiments/evaluate.py --grupo referencia   # baseline e referências
    python experiments/evaluate.py --grupo nucleo       # E1, E2, E3, E5, E9
    python experiments/evaluate.py --grupo extras       # E6, E7, E8
    python experiments/evaluate.py --resumo

Pesos (KAIR) e imagens (Kodak) são baixados automaticamente.
A execução retoma de onde parou: o que já está no CSV não é refeito.
Se o código mudar, apague os CSVs afetados.

## O que foi modificado

| ID | Módulo original | Alternativa |
| --- | --- | --- |
| E1 | VST spline | identidade, GAT oráculo, GAT com a e b aprendidos |
| E2 | spline | MLP monotônica (comparar com `duas_splines`) |
| E3 | inversa com alpha e beta | algébrica; segunda spline |
| E4 | inferência com DRUNet | FFDNet; DRUNet de ponto cego |
| E5 | 4 vizinhos, passo 4 | 8 vizinhos; passo 2 e 8 |
| E6 | 128 nós | 8, 32, 256 |
| E7 | sigma = 25 | 15, 50 |
| E8 | treino com FFDNet | treino com DRUNet |
| E9 | normalização min-max | nenhuma; média e desvio |

## Protocolo

- Baseline: Noise2VST† (treino FFDNet, inferência DRUNet), 2000 iterações.
- Kodak, uma realização de ruído por imagem (o artigo usa 10).
- Poisson com lambda uniforme em [5, 50], um valor por imagem.
- PSNR e SSIM na imagem RGB inteira, saída recortada em [0, 1], sem quantização.
- SSIM: scikit-image, janela gaussiana com sigma 1.5. Pode diferir da implementação dos autores.
- E9 média e desvio: a entrada é levada a média 0.5 e desvio 0.2 (escolha nossa).
- `gat_oraculo` usa o lambda verdadeiro.
- Em `identidade_s*`, escolher o melhor sigma usa a imagem limpa: favorece essa referência.
- E8 não inclui denoiser cego (DnCNN).
