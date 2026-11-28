"""Placa 2D con barrera aislante parcial: volúmenes de control + Euler implícito.

Todas las magnitudes en SI. Se resuelve el exceso térmico theta = T - T_inf.
Ecuación discreta por celda P (extensiva, en W):
    C_P (theta_P^{n+1} - theta_P^n)/dt = sum_caras G_f (theta_V - theta_P)
                                          - Gr_P theta_P + Phi_in,P(t_{n+1})
con G_f = b*A_cara/(d_P/k_P + d_V/k_V)  (resistencias en serie, d = media celda),
Robin:  Gr = b*dy/(dx/(2k) + 1/h),   Neumann: Phi_in = q'' * b * dy * fraccion.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------- parámetros por defecto (valores didácticos, SI) ----------------
P0 = dict(
    Lx=0.30, Ly=0.20, b=0.01,          # m
    xb=0.14, tb=0.02, wo=0.04,         # barrera: x inicial, espesor, ancho de abertura (m)
    kA=200.0, rcA=2.4e6,               # material A (zona caliente), W/(m K), J/(m3 K)
    kB=30.0,  rcB=3.0e6,               # material B (región protegida)
    kbar=0.5, rcbar=1.5e6,             # barrera
    hc=40.0, Tinf=300.0,               # Robin borde derecho, W/(m2 K), K
    q0=3.0e4, y1=0.02, y2=0.08,        # Neumann borde izquierdo: W/m2, tramo [y1,y2]
    tp=300.0, tf=4000.0,               # duración del pulso y tiempo final (s)
    roi=(0.18, 0.26, 0.12, 0.18),      # región protegida x0,x1,y0,y1 (m)
    h=0.005, dt=10.0,                  # tamaño de celda (m) y paso temporal (s)
)


def malla(p, modo, yc=None, ny=None):
    """Propiedades por celda. modo: 'sin' | 'continua' | 'abertura' (centro yc)."""
    h = p['h']
    nx = int(round(p['Lx'] / h))
    ny = ny or int(round(p['Ly'] / h))
    dx = p['Lx'] / nx
    dy = p['Ly'] / ny
    xc = (np.arange(nx) + 0.5) * dx
    yc_ = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc_)                      # forma (ny, nx)
    en_A = X < p['xb'] + p['tb']                     # la columna de la barrera pertenece a A
    k = np.where(en_A, p['kA'], p['kB'])
    rc = np.where(en_A, p['rcA'], p['rcB'])
    col = (X > p['xb']) & (X < p['xb'] + p['tb'])    # columnas ocupadas por la barrera
    if modo == 'continua':
        sol = col
    elif modo == 'abertura':
        sol = col & ~((Y > yc - p['wo'] / 2) & (Y < yc + p['wo'] / 2))
    else:
        sol = np.zeros_like(col)
    k = np.where(sol, p['kbar'], k)
    rc = np.where(sol, p['rcbar'], rc)
    x0, x1, y0, y1 = p['roi']
    roi = (X > x0) & (X < x1)
    if ny > 1:
        roi = roi & (Y > y0) & (Y < y1)
    return dict(nx=nx, ny=ny, dx=dx, dy=dy, X=X, Y=Y, k=k, rc=rc, sol=sol, roi=roi)


def ensamblar(p, g):
    """Matriz de conductancias K (W/K, sin Robin), vector Gr, capacidades C, Neumann."""
    nx, ny, dx, dy, b = g['nx'], g['ny'], g['dx'], g['dy'], p['b']
    k = g['k']
    N = nx * ny
    idx = np.arange(N).reshape(ny, nx)
    I, J, V = [], [], []
    # caras este-oeste: resistencias en serie de ambas medias celdas
    G = b * dy / (dx / (2 * k[:, :-1]) + dx / (2 * k[:, 1:]))
    a, c, Gv = idx[:, :-1].ravel(), idx[:, 1:].ravel(), G.ravel()
    I += [a, c, a, c]; J += [a, c, c, a]; V += [Gv, Gv, -Gv, -Gv]
    # caras norte-sur
    if ny > 1:
        G = b * dx / (dy / (2 * k[:-1, :]) + dy / (2 * k[1:, :]))
        a, c, Gv = idx[:-1, :].ravel(), idx[1:, :].ravel(), G.ravel()
        I += [a, c, a, c]; J += [a, c, c, a]; V += [Gv, Gv, -Gv, -Gv]
    K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, N))
    Gr = np.zeros((ny, nx))
    Gr[:, -1] = b * dy / (dx / (2 * k[:, -1]) + 1.0 / p['hc'])   # Robin, borde derecho
    C = (g['rc'] * dx * dy * b).ravel()
    # Neumann en el borde izquierdo: fracción de cada celda cubierta por [y1, y2]
    ylo = np.arange(ny) * dy
    yhi = ylo + dy
    f = np.clip(np.minimum(yhi, p['y2']) - np.maximum(ylo, p['y1']), 0, None) / dy
    Phi = np.zeros((ny, nx))
    Phi[:, 0] = p['q0'] * f * b * dy          # W por celda mientras dura el pulso
    return K, Gr.ravel(), C, Phi.ravel()


def simular(p, modo, yc=None, ny=None, guardar=()):
    g = malla(p, modo, yc, ny)
    K, Gr, C, Phi = ensamblar(p, g)
    nx, ny, dx, dy, b, dt = g['nx'], g['ny'], g['dx'], g['dy'], p['b'], p['dt']
    N = nx * ny
    M = (sp.diags(C / dt) + K + sp.diags(Gr)).tocsc()
    lu = spla.splu(M)                          # M es constante: se factoriza una sola vez
    nt = int(round(p['tf'] / dt))
    th = np.zeros(N)
    roi = g['roi'].ravel()
    A_mask = (g['X'] < p['xb']).ravel()
    B_out = ((g['X'] > p['xb'] + p['tb']) & ~g['roi']).ravel()
    S = {k_: [0.0] for k_ in ('t', 'roi_max', 'roi_mean', 'A_max', 'Bout_max',
                              'E_in', 'E_st', 'E_loss', 'E_roi', 'E_bar', 'E_ab')}
    S['snaps'] = {}
    # flujo a través de la cara derecha de la columna de barrera
    cols = np.where(np.abs(g['X'][0] - (p['xb'] + p['tb'] / 2)) < p['tb'] / 2)[0]
    ib = cols[-1] if len(cols) else None
    if ib is not None:
        idxm = np.arange(N).reshape(ny, nx)
        Pc, Vc = idxm[:, ib].ravel(), idxm[:, ib + 1].ravel()
        kc, kv = g['k'][:, ib], g['k'][:, ib + 1]
        Gface = b * dy / (dx / (2 * kc) + dx / (2 * kv))
        es_sol = g['sol'][:, ib]
    Ein = Eloss = Ebar = Eab = 0.0
    for n in range(1, nt + 1):
        t = n * dt
        q_on = 1.0 if t <= p['tp'] + 1e-9 else 0.0
        th = lu.solve(C / dt * th + q_on * Phi)
        Ein += q_on * Phi.sum() * dt
        Eloss += float((Gr * th).sum()) * dt
        if ib is not None:
            Phif = Gface * (th[Pc] - th[Vc])
            Ebar += float(Phif[es_sol].sum()) * dt
            Eab += float(Phif[~es_sol].sum()) * dt
        vals = dict(t=t, roi_max=th[roi].max(), roi_mean=th[roi].mean(), A_max=th[A_mask].max(),
                    Bout_max=th[B_out].max(), E_in=Ein, E_st=float((C * th).sum()), E_loss=Eloss,
                    E_roi=float((C * th)[roi].sum()), E_bar=Ebar, E_ab=Eab)
        for k_, v in vals.items():
            S[k_].append(v)
        for ts in guardar:
            if abs(t - ts) < dt / 2:
                S['snaps'][ts] = th.reshape(ny, nx).copy()
    for k_ in ('t', 'roi_max', 'roi_mean', 'A_max', 'Bout_max', 'E_in', 'E_st', 'E_loss',
               'E_roi', 'E_bar', 'E_ab'):
        S[k_] = np.array(S[k_])
    S['balance'] = S['E_in'] - S['E_st'] - S['E_loss']
    S['g'] = g
    S['p'] = p
    S['theta_final'] = th.reshape(ny, nx)
    return S


def t_umbral(S, thr):
    """Primer instante con roi_max >= thr (interpolación lineal); nan si no se alcanza."""
    r, t = S['roi_max'], S['t']
    i = np.where(r >= thr)[0]
    if len(i) == 0:
        return np.nan
    i = i[0]
    return t[i - 1] + (thr - r[i - 1]) / (r[i] - r[i - 1]) * (t[i] - t[i - 1])
