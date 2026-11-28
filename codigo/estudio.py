"""Estudio principal (ejecutar: python3 estudio.py). Genera figuras/ y resultados/."""
import copy
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from barrera import P0, simular, t_umbral

THR = 1.0                    # umbral común de exceso térmico en la región protegida (K)
FIG = '../figuras/'
RES = '../resultados/'
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': .3})


def flujos(g, th):
    """Flujo de calor (W/m2) en los centros, promediando los flujos conservativos de las caras
    (resistencias en serie), de modo que sea continuo a través de interfaces."""
    k, dx, dy = g['k'], g['dx'], g['dy']
    fx = (th[:, :-1] - th[:, 1:]) / (dx / (2 * k[:, :-1]) + dx / (2 * k[:, 1:]))   # + hacia x creciente
    fy = (th[:-1, :] - th[1:, :]) / (dy / (2 * k[:-1, :]) + dy / (2 * k[1:, :]))
    qx = np.zeros_like(th)
    qy = np.zeros_like(th)
    qx[:, 0], qx[:, -1] = fx[:, 0], fx[:, -1]
    qx[:, 1:-1] = 0.5 * (fx[:, :-1] + fx[:, 1:])
    qy[0, :], qy[-1, :] = fy[0, :], fy[-1, :]
    qy[1:-1, :] = 0.5 * (fy[:-1, :] + fy[1:, :])
    return qx, qy

casos = [('Sin barrera', 'sin', None), ('Barrera continua', 'continua', None),
         ('Abertura inferior (yc=0,02 m)', 'abertura', 0.02),
         ('Abertura central (yc=0,10 m)', 'abertura', 0.10),
         ('Abertura superior (yc=0,18 m)', 'abertura', 0.18)]
SNAP = [300.0, 1000.0]
R = {}
for nom, modo, yc in casos:
    R[nom] = simular(P0, modo, yc, guardar=SNAP)

# ---------------------------------------------------------------- tabla principal
filas = []
for nom, S in R.items():
    i = np.argmax(S['roi_max'])
    Ein = S['E_in'][-1]
    filas.append(dict(caso=nom, roi_max_K=S['roi_max'].max(), t_pico_s=S['t'][i],
                      t_umbral_s=t_umbral(S, THR), A_max_K=S['A_max'].max(),
                      Bout_max_K=S['Bout_max'].max(), E_roi_J=S['E_roi'].max(),
                      E_roi_pct=100 * S['E_roi'].max() / Ein,
                      E_barrera_J=S['E_bar'][-1], E_abertura_J=S['E_ab'][-1],
                      balance_rel=np.abs(S['balance']).max() / Ein))
with open(RES + 'tabla_principal.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
    w.writeheader()
    w.writerows(filas)
for r in filas:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

# ---------------------------------------------------------------- fig 1: esquema
p = P0
fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.add_patch(Rectangle((0, 0), p['xb'], p['Ly'], fc='#f4c7b8', ec='k'))
ax.add_patch(Rectangle((p['xb'] + p['tb'], 0), p['Lx'] - p['xb'] - p['tb'], p['Ly'], fc='#cfe0f1', ec='k'))
ax.add_patch(Rectangle((p['xb'], 0), p['tb'], p['Ly'], fc='#555555', ec='k'))
ax.add_patch(Rectangle((p['xb'], 0.08), p['tb'], p['wo'], fc='#f4c7b8', ec='k', hatch='//'))
x0, x1, y0, y1 = p['roi']
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='none', ec='g', lw=2))
ax.annotate('', xy=(0.0, 0.05), xytext=(-0.03, 0.05), arrowprops=dict(arrowstyle='->', color='r', lw=2))
ax.plot([0, 0], [p['y1'], p['y2']], 'r', lw=4)
ax.text(-0.005, 0.095, r"Neumann $q''_0$", ha='right', color='r')
ax.plot([p['Lx']] * 2, [0, p['Ly']], 'b', lw=4)
ax.text(p['Lx'] + 0.004, 0.10, 'Robin\n$h,\\,T_\\infty$', color='b', va='center')
ax.text(0.07, 0.17, 'A (caliente)\n$k_A=200$', ha='center')
ax.text(0.23, 0.04, 'B\n$k_B=30$', ha='center')
ax.text(p['xb'] + p['tb'] / 2, 0.205, 'barrera\n$k=0{,}5$', ha='center', fontsize=7)
ax.text((x0 + x1) / 2, (y0 + y1) / 2, 'ROI', ha='center', va='center', color='g')
ax.text(0.165, 0.10, 'abertura\n(posición\nvariable)', ha='left', fontsize=6, va='center')
ax.set_xlim(-0.09, 0.345)
ax.set_ylim(-0.01, 0.235)
ax.set_aspect('equal')
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.text(0.15, -0.0, 'bordes superior e inferior: Neumann nulo', ha='center', va='top', fontsize=6)
fig.tight_layout()
fig.savefig(FIG + 'fig01_esquema.png')
plt.close(fig)

# ---------------------------------------------------------------- fig 2: mapas
sel = ['Sin barrera', 'Barrera continua', 'Abertura inferior (yc=0,02 m)',
       'Abertura central (yc=0,10 m)', 'Abertura superior (yc=0,18 m)']
for ts in SNAP:
    fig, axs = plt.subplots(2, 3, figsize=(8.4, 4.6), sharex=True, sharey=True)
    vmax = max(R[n]['snaps'][ts].max() for n in sel)
    for ax, nom in zip(axs.ravel(), sel):
        S = R[nom]
        g = S['g']
        th = S['snaps'][ts]
        im = ax.imshow(th, origin='lower', extent=[0, p['Lx'], 0, p['Ly']], cmap='inferno',
                       vmin=0, vmax=vmax)
        ax.contour(g['X'], g['Y'], np.where(g['sol'], 1, 0), levels=[0.5], colors='c', linewidths=.8)
        # flujo de calor: q = -k grad T
        qx, qy = flujos(g, th)
        st = max(1, int(round(0.02 / g['dx'])))
        mod = np.hypot(qx, qy) + 1e-30
        ax.quiver(g['X'][::st, ::st], g['Y'][::st, ::st], (qx / mod)[::st, ::st], (qy / mod)[::st, ::st],
                  color='w', scale=20, width=.006, pivot='mid')
        x0, x1, y0, y1 = p['roi']
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='none', ec='lime', lw=1))
        ax.set_title(nom, fontsize=7)
        ax.grid(False)
    axs.ravel()[-1].axis('off')
    cb = fig.colorbar(im, ax=axs.ravel().tolist(), shrink=.8)
    cb.set_label(r'$\theta = T - T_\infty$ (K)')
    for ax in axs[1]:
        ax.set_xlabel('x (m)')
    for ax in axs[:, 0]:
        ax.set_ylabel('y (m)')
    fig.savefig(FIG + 'fig02_mapas_t%d.png' % ts, bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------- fig 3: curvas
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
for nom, S in R.items():
    axs[0].plot(S['t'], S['roi_max'], label=nom)
    axs[1].plot(S['t'], S['E_roi'] / S['E_in'][-1] * 100, label=nom)
axs[0].axhline(THR, color='k', ls=':', lw=.8)
axs[0].set_xlabel('t (s)')
axs[0].set_ylabel(r'$\theta_{max}$ en la región protegida (K)')
axs[1].set_xlabel('t (s)')
axs[1].set_ylabel('Energía en la ROI (% de la entregada)')
axs[0].legend(fontsize=6)
fig.tight_layout()
fig.savefig(FIG + 'fig03_curvas.png')
plt.close(fig)

# ---------------------------------------------------------------- fig 4: paso por barrera vs abertura
fig, ax = plt.subplots(figsize=(5.5, 3))
nombres = [n for n in R if n != 'Sin barrera']
bar = [R[n]['E_bar'][-1] for n in nombres]
ab = [R[n]['E_ab'][-1] for n in nombres]
xx = np.arange(len(nombres))
ax.bar(xx - .2, bar, .4, label='a través del material de la barrera')
ax.bar(xx + .2, ab, .4, label='a través de la abertura')
ax.set_xticks(xx)
ax.set_xticklabels(['continua', 'inferior', 'central', 'superior'])
ax.set_ylabel('Energía acumulada a t = 4000 s (J)')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG + 'fig04_paso_vs_desvio.png')
plt.close(fig)

# ---------------------------------------------------------------- fig 5: balance
fig, ax = plt.subplots(figsize=(5.5, 3))
S = R['Abertura central (yc=0,10 m)']
ax.plot(S['t'], S['E_in'], label='entregada')
ax.plot(S['t'], S['E_st'], label='almacenada')
ax.plot(S['t'], S['E_loss'], label='cedida al ambiente (Robin)')
ax.plot(S['t'], S['E_st'] + S['E_loss'], 'k:', label='almacenada + cedida')
ax.set_xlabel('t (s)')
ax.set_ylabel('Energía (J)')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG + 'fig05_balance.png')
plt.close(fig)

# ---------------------------------------------------------------- refinamiento espacial y temporal
ref = []
for h in (0.01, 0.005, 0.0025):
    pp = copy.deepcopy(P0)
    pp['h'] = h
    S = simular(pp, 'abertura', 0.10)
    ref.append(('h', h, pp['dt'], S['roi_max'].max(), t_umbral(S, THR), S['E_bar'][-1], S['E_ab'][-1]))
for dt in (20.0, 10.0, 5.0, 2.5):
    pp = copy.deepcopy(P0)
    pp['dt'] = dt
    S = simular(pp, 'abertura', 0.10)
    ref.append(('dt', pp['h'], dt, S['roi_max'].max(), t_umbral(S, THR), S['E_bar'][-1], S['E_ab'][-1]))
with open(RES + 'refinamiento.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['variable', 'h_m', 'dt_s', 'roi_max_K', 't_umbral_s', 'E_barrera_J', 'E_abertura_J'])
    w.writerows(ref)
for r in ref:
    print(r)

# refinamiento para los cinco casos (h = 0,01 / 0,005 / 0,0025) en el pico y el tiempo de umbral
tab_h = []
for nom, modo, yc in casos:
    fila = [nom]
    for h in (0.01, 0.005, 0.0025):
        pp = copy.deepcopy(P0)
        pp['h'] = h
        S = simular(pp, modo, yc)
        fila += [S['roi_max'].max(), t_umbral(S, THR)]
    tab_h.append(fila)
with open(RES + 'refinamiento_casos.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['caso', 'pico_h010', 't_h010', 'pico_h005', 't_h005', 'pico_h0025', 't_h0025'])
    w.writerows(tab_h)
for r in tab_h:
    print(r)

# ---------------------------------------------------------------- aproximación de capas 1D
S1 = simular(P0, 'continua', ny=1)
S2 = R['Barrera continua']
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.plot(S2['t'], S2['roi_mean'], label='2D, barrera continua')
ax.plot(S1['t'], S1['roi_mean'], '--', label='1D de capas (flujo repartido en todo el alto)')
S3 = R['Abertura central (yc=0,10 m)']
ax.plot(S3['t'], S3['roi_mean'], label='2D, abertura central')
ax.set_xlabel('t (s)')
ax.set_ylabel(r'$\theta$ medio en la región protegida (K)')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG + 'fig06_capas_1D.png')
plt.close(fig)
print('1D: pico medio %.3f K, t_umbral(media) 2D-continua %.3f' % (S1['roi_mean'].max(), S2['roi_mean'].max()))
print('1D vs 2D continua: max|dif| curva roi_mean = %.3e K' % np.abs(S1['roi_mean'] - S2['roi_mean']).max())
print('pico medio ROI abertura central: %.3f K' % S3['roi_mean'].max())
with open(RES + 'capas1D.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['caso', 'pico_medio_ROI_K', 'dif_max_vs_2D_continua_K'])
    w.writerow(['1D capas', S1['roi_mean'].max(), np.abs(S1['roi_mean'] - S2['roi_mean']).max()])
    w.writerow(['2D continua', S2['roi_mean'].max(), 0.0])
    w.writerow(['2D abertura central', S3['roi_mean'].max(), np.abs(S3['roi_mean'] - S2['roi_mean']).max()])

# ---------------------------------------------------------------- barrido de posiciones (extensión)
ycs = np.arange(0.02, 0.181, 0.02)
esc = []
for yc in ycs:
    S = simular(P0, 'abertura', round(yc, 4))
    esc.append((yc, S['roi_max'].max(), t_umbral(S, THR), S['A_max'].max(), S['Bout_max'].max()))
esc = np.array(esc)
np.savetxt(RES + 'barrido_posicion.csv', esc, delimiter=',', header='yc_m,roi_max_K,t_umbral_s,A_max_K,Bout_max_K',
           comments='')
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
axs[0].plot(esc[:, 0], esc[:, 1], 'o-')
axs[0].axhline(R['Barrera continua']['roi_max'].max(), color='k', ls=':', label='barrera continua')
axs[0].set_xlabel('centro de la abertura $y_c$ (m)')
axs[0].set_ylabel(r'$\theta_{max}$ región protegida (K)')
axs[0].legend(fontsize=7)
axs[1].plot(esc[:, 0], esc[:, 3], 's-', label='zona caliente A (máx.)')
axs[1].plot(esc[:, 0], esc[:, 4], '^-', label='B fuera de la región protegida (máx.)')
axs[1].axhline(R['Barrera continua']['A_max'].max(), color='k', ls=':', lw=.8)
axs[1].set_xlabel('centro de la abertura $y_c$ (m)')
axs[1].set_ylabel(r'$\theta_{max}$ (K)')
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG + 'fig07_barrido_posicion.png')
plt.close(fig)
print(np.round(esc, 3))
