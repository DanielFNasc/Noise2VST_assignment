"""Variantes de módulos do Noise2VST (Trabalho Final).

Nada em src/ é alterado: cada troca é feita por fora do código dos autores.
"""
import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn

import noise2vst.models.noise2vst as n2v

SIGMA_PADRAO = 25.0          # em níveis de 0 a 255, como no artigo
MEDIA_REF, DESVIO_REF = 0.5, 0.2  # alvo da normalização média/desvio (escolha nossa)


# ---------------------------------------------------------------------------
# Normalização e denoiser (E7, E9)
# ---------------------------------------------------------------------------
def make_denoiser(rede, sigma=SIGMA_PADRAO / 255, norm="minmax"):
    """Embrulha FFDNet/DRUNet com o sigma e a normalização escolhidos."""
    if norm == "minmax":      # original dos autores
        return lambda x: rede(x, sigma=sigma, norm_equiv=True)
    if norm == "nenhuma":
        return lambda x: rede(x, sigma=sigma, norm_equiv=False)
    if norm == "meanstd":
        def denoiser(x):
            media = x.mean()
            desvio = x.std().clamp_min(1e-6)
            y = (x - media) / desvio * DESVIO_REF + MEDIA_REF
            saida = rede(y, sigma=sigma * DESVIO_REF / desvio, norm_equiv=False)
            return (saida - MEDIA_REF) / DESVIO_REF * desvio + media
        return denoiser
    raise ValueError(f"normalização desconhecida: {norm}")


# ---------------------------------------------------------------------------
# Máscara de ponto cego (E4, E5)
# ---------------------------------------------------------------------------
class Donut8(nn.Module):
    """Média dos 8 vizinhos (o original usa só os 4 diretos)."""

    def __init__(self, channel):
        super().__init__()
        self.conv = nn.Conv2d(channel, channel, 3, padding=1, padding_mode="reflect",
                              bias=False, groups=channel)
        kernel = torch.full((3, 3), 1.0 / 8)
        kernel[1, 1] = 0.0
        self.conv.weight.data = kernel.repeat(channel, 1, 1, 1)
        self.conv.requires_grad_(False)

    def forward(self, x):
        return self.conv(x)


KERNELS = {"4": n2v.Donut3x3, "8": Donut8}


@contextmanager
def usar_mascara(nome):
    """Troca temporariamente o kernel que Noise2VST.fit instancia."""
    original = n2v.Donut3x3
    n2v.Donut3x3 = KERNELS[nome]
    try:
        yield
    finally:
        n2v.Donut3x3 = original


def blind_spot(denoiser, kernel_cls, passo=4):
    """Versão de ponto cego do denoiser para a inferência (eq. 13 do artigo).

    Custa canais * passo^2 passagens pela rede (48 para cor e passo 4).
    """
    def forward(x):
        canais = x.shape[1]
        suave = kernel_cls(canais).to(x.device)(x)
        saida = torch.zeros_like(x)
        for c in range(canais):
            for i in range(passo):
                for j in range(passo):
                    mascara = torch.zeros_like(x)
                    mascara[:, c, i::passo, j::passo] = 1.0
                    y = denoiser(suave * mascara + x * (1 - mascara))
                    saida[:, c, i::passo, j::passo] = y[:, c, i::passo, j::passo]
        return saida
    return forward


# ---------------------------------------------------------------------------
# VSTs alternativas (E1, E2)
# ---------------------------------------------------------------------------
def _inv_softplus(y):
    return math.log(math.expm1(y))


class MLPMonotonica(nn.Module):
    """MLP de uma camada oculta, crescente por construção.

    f(z) = a*z + d + soma_k v_k * tanh(w_k*z + b_k), com a, v_k, w_k > 0.
    Começa próxima da identidade. Com 42 unidades tem 128 parâmetros,
    o mesmo que uma spline de 128 nós.
    """

    def __init__(self, ocultas=42):
        super().__init__()
        centros = torch.linspace(0, 1, ocultas)
        self.raw_w = nn.Parameter(torch.full((ocultas,), _inv_softplus(10.0)))
        self.b = nn.Parameter(-10.0 * centros)
        self.raw_v = nn.Parameter(torch.full((ocultas,), -8.0))
        self.raw_a = nn.Parameter(torch.tensor(_inv_softplus(1.0)))
        self.d = nn.Parameter(torch.tensor(0.0))

    def forward(self, z, inverse=False):
        assert not inverse, "a MLP não é invertida; use inverse=False no Noise2VST"
        pos = nn.functional.softplus
        oculta = torch.tanh(z.unsqueeze(-1) * pos(self.raw_w) + self.b)
        return pos(self.raw_a) * z + self.d + (oculta * pos(self.raw_v)).sum(-1)


class GATAprendida(nn.Module):
    """Anscombe generalizada com apenas a e b aprendidos.

    Mesmas fórmulas de f_GAT e f_GAT_inv em utilities.py, aplicadas à imagem
    já normalizada em [0, 1] pelo Noise2VST.
    """

    def __init__(self, a=0.05, sigma_alvo=SIGMA_PADRAO / 255):
        super().__init__()
        self.log_a = nn.Parameter(torch.tensor(math.log(a)))
        # sigma2 = b / a^2 = raw_b^2 (começa em 0.01; em zero o gradiente seria nulo)
        self.raw_b = nn.Parameter(torch.tensor(0.1))
        self.sigma_alvo = sigma_alvo

    def forward(self, z, inverse=False):
        a = self.log_a.exp()
        sigma2 = self.raw_b ** 2
        if not inverse:
            return 2 * self.sigma_alvo * torch.sqrt((z / a + 3 / 8 + sigma2).clamp_min(1e-6))
        x = (z / self.sigma_alvo).clamp_min(1.0)  # evita divisão por valores ~0
        c = math.sqrt(1.5)
        return a * (0.25 * x ** 2 + 0.25 * c / x - 11 / 8 / x ** 2
                    + 5 / 8 * c / x ** 3 - 1 / 8 - sigma2)


# ---------------------------------------------------------------------------
# Configurações dos experimentos
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Variante:
    nome: str
    exp: str
    vst: str = "spline"          # spline | mlp | gat
    inversa: str = "proposta"    # proposta | algebrica | separada
    nos: int = 128
    mascara: str = "4"           # "4" | "8"
    passo: int = 4
    sigma: float = SIGMA_PADRAO
    norm: str = "minmax"         # minmax | nenhuma | meanstd
    treino: str = "ffdnet"       # ffdnet (Noise2VST†) | drunet (versão completa)
    inferencias: tuple = ("drunet",)


def construir_modelo(v):
    if v.vst == "mlp":
        modelo = n2v.Noise2VST(inverse=False)
        modelo.spline1, modelo.spline2 = MLPMonotonica(), MLPMonotonica()
    else:
        modelo = n2v.Noise2VST(nb_knots=v.nos, inverse=(v.inversa != "separada"))
        if v.vst == "gat":
            modelo.spline1 = GATAprendida()
    if v.inversa == "algebrica":  # alpha = beta = 0 e congelados
        modelo.spline1.alpha.requires_grad_(False)
        modelo.spline1.beta.requires_grad_(False)
    return modelo


# E4 não precisa de novo treino: é só inferência diferente sobre o baseline.
BASELINE = Variante("baseline", "E0/E4", inferencias=("drunet", "ffdnet", "cego"))

NUCLEO = [
    Variante("gat_aprendida", "E1", vst="gat"),
    Variante("mlp", "E2", vst="mlp", inversa="separada"),
    Variante("inv_algebrica", "E3", inversa="algebrica"),
    Variante("duas_splines", "E3", inversa="separada"),   # também é a referência do E2
    Variante("sem_norm", "E9", norm="nenhuma"),
    Variante("norm_meanstd", "E9", norm="meanstd"),
    Variante("mascara8", "E5", mascara="8"),
    Variante("passo2", "E5", passo=2),
    Variante("passo8", "E5", passo=8),
]

EXTRAS = [
    Variante("nos8", "E6", nos=8),
    Variante("nos32", "E6", nos=32),
    Variante("nos256", "E6", nos=256),
    Variante("sigma15", "E7", sigma=15.0),
    Variante("sigma50", "E7", sigma=50.0),
    Variante("treino_drunet", "E8", treino="drunet"),
]

TODAS = {v.nome: v for v in [BASELINE] + NUCLEO + EXTRAS}

# Referências sem treino (E1)
SIGMAS_IDENTIDADE = (15, 25, 35, 50)
