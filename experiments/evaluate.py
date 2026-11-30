"""Baseline e trocas de módulos do Noise2VST no Kodak com ruído Poisson.

Exemplos (a partir da raiz do repositório):
    python experiments/evaluate.py --grupo teste
    python experiments/evaluate.py --grupo referencia --saida /caminho/resultados
    python experiments/evaluate.py --grupo nucleo --imagens 8
    python experiments/evaluate.py --variantes mlp duas_splines
    python experiments/evaluate.py --resumo --saida /caminho/resultados
"""
import argparse
import csv
import random
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity

import variants as V
from noise2vst.models.drunet import DRUNet
from noise2vst.models.ffdnet import FFDNet
from noise2vst.utilities.utilities import f_GAT, f_GAT_inv, load_img

URL_PESOS = "https://github.com/cszn/KAIR/releases/download/v1.0/"
URL_KODAK = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"

CAMPOS = ["variante", "inferencia", "exp", "imagem", "modo_lambda", "lambda",
          "iteracoes", "seed", "psnr", "ssim", "params", "t_treino_s", "t_inf_s", "gpu"]
CHAVE = ["variante", "inferencia", "imagem", "modo_lambda", "iteracoes", "seed"]


# ---------------------------------------------------------------------------
# Dados e modelos
# ---------------------------------------------------------------------------
def baixar(url, destino):
    if destino.exists():
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    print("baixando", url)
    parcial = destino.with_name(destino.name + ".parcial")
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido) as resposta, open(parcial, "wb") as f:
        shutil.copyfileobj(resposta, f)
    parcial.rename(destino)
    return destino


def carregar_redes(device):
    pasta = RAIZ / "src" / "noise2vst" / "pretrained_weights"
    redes = {}
    for nome, classe in (("ffdnet", FFDNet), ("drunet", DRUNet)):
        arquivo = baixar(URL_PESOS + f"{nome}_color.pth", pasta / f"{nome}_color.pth")
        rede = classe(color=True).to(device).eval().requires_grad_(False)
        rede.load_state_dict(torch.load(arquivo, map_location=device, weights_only=True),
                             strict=True)
        redes[nome] = rede
    return redes


def gerar_ruido(limpa_cpu, indice, modo_lambda, seed):
    """Ruído Poisson reprodutível (gerado na CPU, igual em qualquer sessão)."""
    g = torch.Generator().manual_seed(1000 * seed + indice)
    u = torch.rand(1, generator=g).item()
    lam = 5 + 45 * u if modo_lambda == "5-50" else float(modo_lambda)
    return torch.poisson(limpa_cpu * lam, generator=g) / lam, lam


# ---------------------------------------------------------------------------
# Métricas e registro
# ---------------------------------------------------------------------------
def metricas(limpa, estimada):
    """PSNR e SSIM na imagem inteira, RGB em [0, 1]."""
    a = limpa[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
    b = estimada[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
    psnr = -10 * np.log10(np.mean((a - b) ** 2))
    ssim = structural_similarity(a, b, data_range=1.0, channel_axis=-1,
                                 gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)
    return float(psnr), float(ssim)


def agora():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def ja_feitos(arquivo):
    if not arquivo.exists():
        return set()
    with open(arquivo, newline="") as f:
        return {tuple(linha[c] for c in CHAVE) for linha in csv.DictReader(f)}


def gravar(arquivo, linha):
    novo = not arquivo.exists()
    with open(arquivo, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        w.writerow(linha)


def salvar_imagem(img, caminho):
    plt.imsave(caminho, img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy())


def salvar_curva(modelo, titulo, caminho, device):
    """Curvas da VST e da inversa, na mesma convenção de display_vst."""
    with torch.no_grad():
        x = torch.linspace(0, 1, 256, device=device)
        y = modelo.spline1(x)
        c = y.min()
        if modelo.inverse:
            xi, yi = y - c, modelo.spline1(y, inverse=True)
        else:
            xi, yi = x - c, modelo.spline2(x)
    x, direta, xi, yi = (t.cpu().numpy() for t in (x, y - c, xi, yi))
    np.savez(caminho.with_suffix(".npz"), x=x, direta=direta, x_inv=xi, inversa=yi)
    plt.figure(figsize=(4, 4))
    plt.plot(x, direta, label="VST")
    plt.plot(xi, yi, label="inversa")
    plt.plot(x, x, "k--", linewidth=0.8, label="identidade")
    plt.title(titulo)
    plt.legend()
    plt.tight_layout()
    plt.savefig(caminho.with_suffix(".png"), dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def rodar(variantes, referencias, n_imagens, inicio, iteracoes, modo_lambda,
          saida, nome, seed):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print("dispositivo:", gpu)

    saida = Path(saida)
    figs = saida / "figuras"
    figs.mkdir(parents=True, exist_ok=True)
    arquivo = saida / f"resultados_{nome}.csv"
    feitos = ja_feitos(arquivo)
    redes = carregar_redes(device)
    falhas = []

    # Laço externo nas imagens: se a sessão cair, todas as variantes
    # já terão sido avaliadas nas mesmas primeiras imagens.
    for indice in range(inicio, inicio + n_imagens):
        t_imagem = agora()
        imagem = f"kodim{indice + 1:02d}"
        caminho = baixar(URL_KODAK.format(indice + 1), RAIZ / "data" / "kodak" / f"{imagem}.png")
        limpa_cpu = load_img(str(caminho))
        ruidosa_cpu, lam = gerar_ruido(limpa_cpu, indice, modo_lambda, seed)
        limpa, ruidosa = limpa_cpu.to(device), ruidosa_cpu.to(device)
        figura = indice == inicio
        if figura:
            salvar_imagem(limpa, figs / f"{imagem}_limpa.png")
            salvar_imagem(ruidosa, figs / f"{imagem}_ruidosa.png")

        def falta(variante, inferencia):
            chave = (variante, inferencia, imagem, modo_lambda, str(iteracoes), str(seed))
            return chave not in feitos

        def registrar(variante, inferencia, exp, est, params, t_treino, t_inf):
            psnr, ssim = metricas(limpa, est)
            gravar(arquivo, {
                "variante": variante, "inferencia": inferencia, "exp": exp,
                "imagem": imagem, "modo_lambda": modo_lambda, "lambda": f"{lam:.3f}",
                "iteracoes": iteracoes, "seed": seed, "psnr": f"{psnr:.4f}",
                "ssim": f"{ssim:.5f}", "params": params,
                "t_treino_s": f"{t_treino:.2f}", "t_inf_s": f"{t_inf:.3f}", "gpu": gpu})
            print(f"  {variante:16s} {inferencia:7s} {psnr:6.2f} dB  {ssim:.4f}"
                  f"  treino {t_treino:6.1f}s  inf {t_inf:5.2f}s")
            if figura:
                salvar_imagem(est, figs / f"{imagem}_{variante}_{inferencia}.png")

        print(f"\n{imagem}  lambda={lam:.2f}")

        # Referências sem treino
        if referencias:
            if falta("ruidosa", "-"):
                registrar("ruidosa", "-", "ref", ruidosa, 0, 0.0, 0.0)
            if falta("gat_oraculo", "drunet"):
                a, alvo = 1 / lam, V.SIGMA_PADRAO / 255
                den = V.make_denoiser(redes["drunet"])
                t0 = agora()
                with torch.no_grad():
                    est = f_GAT_inv(den(f_GAT(ruidosa, a, 0.0, alvo)), a, 0.0, alvo)
                registrar("gat_oraculo", "drunet", "E1", est, 0, 0.0, agora() - t0)
            for s in V.SIGMAS_IDENTIDADE:
                if falta(f"identidade_s{s}", "drunet"):
                    den = V.make_denoiser(redes["drunet"], s / 255)
                    t0 = agora()
                    with torch.no_grad():
                        est = den(ruidosa)
                    registrar(f"identidade_s{s}", "drunet", "E1", est, 0, 0.0, agora() - t0)

        # Variantes com treino
        for v in variantes:
            pendentes = [i for i in v.inferencias if falta(v.nome, i)]
            if not pendentes:
                continue
            try:
                with V.usar_mascara(v.mascara):
                    random.seed(1000 * seed + indice)
                    torch.manual_seed(1000 * seed + indice)
                    modelo = V.construir_modelo(v).to(device)
                    den_treino = V.make_denoiser(redes[v.treino], v.sigma / 255, v.norm)
                    t0 = agora()
                    modelo.fit(ruidosa, den_treino, nb_iterations=iteracoes, stride=v.passo)
                    t_treino = agora() - t0
                params = sum(p.numel() for p in modelo.parameters()
                             if p.requires_grad and p.grad is not None)
                for inf in pendentes:
                    rede = redes["drunet" if inf == "cego" else inf]
                    den = V.make_denoiser(rede, v.sigma / 255, v.norm)
                    if inf == "cego":
                        den = V.blind_spot(den, V.KERNELS[v.mascara], v.passo)
                    t0 = agora()
                    with torch.no_grad():
                        est = modelo(ruidosa, den)
                    registrar(v.nome, inf, v.exp, est, params, t_treino, agora() - t0)
                if figura:
                    salvar_curva(modelo, v.nome, figs / f"{imagem}_vst_{v.nome}", device)
            except Exception:
                traceback.print_exc()
                falhas.append((v.nome, imagem))

        restantes = inicio + n_imagens - indice - 1
        gasto = agora() - t_imagem
        print(f"imagem em {gasto / 60:.1f} min; faltam ~{restantes * gasto / 60:.0f} min")

    if falhas:
        print("\nFALHAS (ver mensagens acima):", falhas)
    else:
        print("\nconcluído sem falhas")


def resumo(saida):
    """Junta todos os CSVs da pasta e compara cada variante com o baseline."""
    arquivos = sorted(Path(saida).glob("resultados_*.csv"))
    if not arquivos:
        print("nenhum resultados_*.csv em", saida)
        return None
    df = pd.concat([pd.read_csv(a, dtype={"modo_lambda": str}) for a in arquivos])
    df = df.drop_duplicates(CHAVE, keep="last")
    linhas = []
    for (modo, iters, seed), grupo in df.groupby(["modo_lambda", "iteracoes", "seed"]):
        base = grupo[(grupo.variante == "baseline") & (grupo.inferencia == "drunet")]
        base = base.set_index("imagem")
        for (variante, inf), g in grupo.groupby(["variante", "inferencia"]):
            g = g.set_index("imagem")
            comuns = g.index.intersection(base.index)  # comparação pareada
            linhas.append({
                "modo_lambda": modo, "iteracoes": iters, "seed": seed,
                "exp": g.exp.iloc[0], "variante": variante, "inferencia": inf,
                "n": len(g), "psnr": g.psnr.mean(), "ssim": g.ssim.mean(),
                "n_pareado": len(comuns),
                "delta_psnr": (g.psnr[comuns] - base.psnr[comuns]).mean(),
                "delta_ssim": (g.ssim[comuns] - base.ssim[comuns]).mean(),
                "params": int(g.params.iloc[0]),
                "t_treino_s": g.t_treino_s.mean(), "t_inf_s": g.t_inf_s.mean()})
    tabela = pd.DataFrame(linhas).sort_values(
        ["modo_lambda", "iteracoes", "exp", "variante", "inferencia"])
    tabela.to_csv(Path(saida) / "resumo.csv", index=False, float_format="%.4f")
    print(tabela.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return tabela


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grupo", choices=["teste", "referencia", "nucleo", "extras"])
    p.add_argument("--variantes", nargs="+", choices=sorted(V.TODAS))
    p.add_argument("--imagens", type=int, default=24, help="quantas imagens do Kodak")
    p.add_argument("--inicio", type=int, default=0, help="índice da primeira (0 = kodim01)")
    p.add_argument("--iteracoes", type=int, default=2000)
    p.add_argument("--lam", default="5-50", help='"5-50" (Tabela 1) ou um valor, ex.: 30')
    p.add_argument("--saida", default=str(RAIZ / "resultados"))
    p.add_argument("--nome", default="geral", help="sufixo do CSV (um por pessoa)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resumo", action="store_true")
    args = p.parse_args()

    if args.resumo:
        resumo(args.saida)
        return
    if not args.grupo and not args.variantes:
        p.error("informe --grupo, --variantes ou --resumo")
    if args.inicio < 0 or args.inicio + args.imagens > 24:
        p.error("o Kodak tem 24 imagens")

    if args.variantes:
        variantes, referencias = [V.TODAS[n] for n in args.variantes], False
    elif args.grupo == "referencia":
        variantes, referencias = [V.BASELINE], True
    elif args.grupo == "nucleo":
        variantes, referencias = V.NUCLEO, False
    elif args.grupo == "extras":
        variantes, referencias = V.EXTRAS, False
    else:  # teste: passa por todos os caminhos do código, sem valor científico
        variantes, referencias = list(V.TODAS.values()), True
        args.imagens, args.iteracoes = 1, 30
        args.saida = str(Path(args.saida) / "teste")
        shutil.rmtree(args.saida, ignore_errors=True)

    rodar(variantes, referencias, args.imagens, args.inicio, args.iteracoes,
          args.lam, args.saida, args.nome, args.seed)
    resumo(args.saida)


if __name__ == "__main__":
    main()
