"""Verificaciones del solver (ejecutar: python3 verificaciones.py).
Escribe resultados/verificaciones.txt"""
import copy
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from barrera import P0, malla, ensamblar, simular

out = []


def log(s=""):
    print(s)
    out.append(s)


# ---------------------------------------------------------------- V1 Neumann + homogéneo
log("V1  Placa homogénea aislada con Neumann uniforme en x=0 (solución en serie, 1D)")
k0, rc0, L = 100.0, 2.0e6, 0.30
alpha = k0 / rc0
for h, dt in [(0.01, 5.0), (0.005, 2.5), (0.005, 0.5)]:
    p = copy.deepcopy(P0)
    p.update(kA=k0, kB=k0, kbar=k0, rcA=rc0, rcB=rc0, rcbar=rc0, hc=1e-12,
             y1=0.0, y2=p['Ly'], q0=1.0e4, tp=1e9, tf=500.0, h=h, dt=dt)
    S = simular(p, 'sin')
    th = S['theta_final']
    g = S['g']
    xi = g['X'][0] / L
    tau = alpha * p['tf'] / L**2
    n = np.arange(1, 400)[:, None]
    ana = (p['q0'] * L / k0) * (tau + 1 / 3 - xi + xi**2 / 2
                                - 2 / np.pi**2 * (np.cos(n * np.pi * xi) * np.exp(-n**2 * np.pi**2 * tau) / n**2).sum(0))
    err = np.abs(th - ana[None, :]).max()
    dy_unif = np.abs(th - th[:1, :]).max()
    Eesp = p['q0'] * p['Ly'] * p['b'] * p['tf']
    log("   h=%.4f m, dt=%.2f s: error max vs serie = %.3e K (%.2e relativo a theta(0)); "
        "no uniformidad en y = %.1e K; |E_alm - q A t|/E = %.1e" %
        (h, dt, err, err / ana[0], dy_unif, abs(S['E_st'][-1] - Eesp) / Eesp))

# ---------------------------------------------------------------- V2 límite homogéneo
log("\nV2  Límite homogéneo: barrera con las propiedades del material base = placa sin barrera")
p = copy.deepcopy(P0)
p.update(kA=50.0, kB=50.0, kbar=50.0, rcA=2.5e6, rcB=2.5e6, rcbar=2.5e6, tf=1000.0)
S1 = simular(p, 'sin')
S2 = simular(p, 'abertura', yc=0.10)
S3 = simular(p, 'continua')
log("   max|theta_barrera_continua - theta_sin| = %.2e K ; abertura vs sin = %.2e K" %
    (np.abs(S3['theta_final'] - S1['theta_final']).max(), np.abs(S2['theta_final'] - S1['theta_final']).max()))

# ---------------------------------------------------------------- V3 capas estacionarias
log("\nV3  Conducción estacionaria en capas A | barrera | B (Neumann q en x=0, Robin en x=Lx)")
p = copy.deepcopy(P0)
p.update(y1=0.0, y2=p['Ly'])
for h in (0.01, 0.005):
    p['h'] = h
    g = malla(p, 'continua')
    K, Gr, C, Phi = ensamblar(p, g)
    th = spla.spsolve((K + sp.diags(Gr)).tocsc(), Phi).reshape(g['ny'], g['nx'])
    q = p['q0']
    x = g['X'][0]
    xb, tb, Lx = p['xb'], p['tb'], p['Lx']
    ana = np.where(x > xb + tb, q / p['hc'] + q * (Lx - x) / p['kB'],
          np.where(x > xb, q / p['hc'] + q * (Lx - xb - tb) / p['kB'] + q * (xb + tb - x) / p['kbar'],
                   q / p['hc'] + q * (Lx - xb - tb) / p['kB'] + q * tb / p['kbar'] + q * (xb - x) / p['kA']))
    log("   h=%.4f m: error max = %.2e K sobre theta(0) = %.2f K; uniformidad en y = %.1e K" %
        (h, np.abs(th - ana[None, :]).max(), ana[0], np.abs(th - th[:1]).max()))
    # flujo total entregado al ambiente = potencia de entrada
    log("      potencia cedida por Robin = %.4f W ; potencia de entrada = %.4f W" %
        ((Gr * th.ravel()).sum(), Phi.sum()))

# ---------------------------------------------------------------- V4 signo del Neumann
log("\nV4  Signo del Neumann: flujo saliente positivo debe retirar energía")
p = copy.deepcopy(P0)
p.update(q0=-1.0e4, hc=1e-12, tp=1e9, tf=200.0)
S = simular(p, 'sin')
log("   q0 < 0 (sale): energía almacenada final = %.3e J (debe ser negativa y = q0*A*t = %.3e J)" %
    (S['E_st'][-1], p['q0'] * (p['y2'] - p['y1']) * p['b'] * p['tf']))

# ---------------------------------------------------------------- V5 Gauss-Seidel vs directo
log("\nV5  Error iterativo: primer paso implícito (abertura central) con Gauss-Seidel vs LU")
p = copy.deepcopy(P0)
g = malla(p, 'abertura', 0.10)
K, Gr, C, Phi = ensamblar(p, g)
M = (sp.diags(C / p['dt']) + K + sp.diags(Gr)).tocsr()
rhs = Phi.copy()                      # theta^0 = 0
x_dir = spla.spsolve(M.tocsc(), rhs)
DL = sp.tril(M, 0, format='csr')
U = sp.triu(M, 1, format='csr')
x = np.zeros_like(rhs)
tols = [1e-3, 1e-6, 1e-9]
res0 = np.abs(rhs).max()
t0 = time.time()
reportadas = set()
for it in range(1, 200001):
    x = spla.spsolve_triangular(DL, rhs - U @ x, lower=True)
    r = np.abs(rhs - M @ x).max()
    for tl in tols:
        if r / res0 <= tl and tl not in reportadas:
            reportadas.add(tl)
            log("   residuo relativo <= %.0e en %d barridos: |theta_GS - theta_LU|max = %.2e K" %
                (tl, it, np.abs(x - x_dir).max()))
    if len(reportadas) == len(tols):
        break
log("   (%.1f s; matriz de %d incógnitas)" % (time.time() - t0, M.shape[0]))

open('../resultados/verificaciones.txt', 'w', encoding='utf-8').write("\n".join(out) + "\n")
