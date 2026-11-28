"""Genera informe/tablas.tex a partir de resultados/*.csv (ejecutar tras estudio.py)."""
import csv
def fm(x, d=2):
    return ('%.*f' % (d, float(x))).replace('.', '{,}')
rows = list(csv.DictReader(open('../resultados/tabla_principal.csv', encoding='utf-8')))
o = []
o.append(r"\begin{tabular}{lrrrrr}\toprule")
o.append(r"Caso & $\theta_{\max}^{\rm ROI}$ (K) & $t_{\rm pico}$ (s) & $t_{1\,\rm K}$ (s) & $E_{\rm ROI}^{\max}$ (J) & $E_{\rm ROI}^{\max}/E_{\rm in}$ (\%) \\ \midrule")
for r in rows:
    o.append("%s & $%s$ & %s & %s & %s & %s \\\\" % (r['caso'], fm(r['roi_max_K']), fm(r['t_pico_s'],0), fm(r['t_umbral_s'],0),
             fm(r['E_roi_J'],0), fm(r['E_roi_pct'],1)))
o.append(r"\bottomrule\end{tabular}")
open('../informe/tabla_principal.tex', 'w', encoding='utf-8').write("\n".join(o))
o = []
o.append(r"\begin{tabular}{lrrrrr}\toprule")
o.append(r"Caso & $\theta_{\max}^{A}$ (K) & $\theta_{\max}^{B\setminus {\rm ROI}}$ (K) & $E_{\rm barrera}$ (J) & $E_{\rm abertura}$ (J) & \% por material \\ \midrule")
for r in rows:
    eb, ea = float(r['E_barrera_J']), float(r['E_abertura_J'])
    pct = '--' if r['caso'] == 'Sin barrera' else fm(100*eb/(eb+ea), 1)
    ebs = '--' if r['caso'] == 'Sin barrera' else fm(eb, 0)
    o.append("%s & %s & %s & %s & %s & %s \\\\" % (r['caso'], fm(r['A_max_K']), fm(r['Bout_max_K']), ebs, fm(ea, 0), pct))
o.append(r"\bottomrule\end{tabular}")
open('../informe/tabla_flujos.tex', 'w', encoding='utf-8').write("\n".join(o))
rows = list(csv.reader(open('../resultados/refinamiento_casos.csv', encoding='utf-8')))[1:]
o = [r"\begin{tabular}{lrrrrrr}\toprule", r"& \multicolumn{2}{c}{$h=10$ mm} & \multicolumn{2}{c}{$h=5$ mm} & \multicolumn{2}{c}{$h=2{,}5$ mm} \\",
     r"Caso & $\theta_{\max}$ & $t_{1\,\rm K}$ & $\theta_{\max}$ & $t_{1\,\rm K}$ & $\theta_{\max}$ & $t_{1\,\rm K}$ \\ \midrule"]
for r in rows:
    o.append(r[0] + " & " + " & ".join([fm(r[i], 2) if i % 2 else fm(r[i], 0) for i in range(1, 7)]) + r" \\")
o.append(r"\bottomrule\end{tabular}")
# cada par es (pico, t): columnas 1,3,5 son picos y 2,4,6 son tiempos
o2 = [o[0], o[1], o[2], o[3]]
for r in rows:
    vals = [fm(r[1],2), fm(r[2],0), fm(r[3],2), fm(r[4],0), fm(r[5],2), fm(r[6],0)]
    o2.append(r[0] + " & " + " & ".join(vals) + r" \\")
o2.append(r"\bottomrule\end{tabular}")
open('../informe/tabla_refinamiento.tex', 'w', encoding='utf-8').write("\n".join(o2))
rows = list(csv.DictReader(open('../resultados/refinamiento.csv')))
o = [r"\begin{tabular}{lrrrr}\toprule", r"Variable & valor & $\theta_{\max}$ (K) & $t_{1\,\rm K}$ (s) & $E_{\rm barrera}$ (J) \\ \midrule"]
for r in rows:
    if r['variable'] == 'dt':
        o.append("$\\Delta t$ & %s s & %s & %s & %s \\\\" % (fm(r['dt_s'],1), fm(r['roi_max_K'],3), fm(r['t_umbral_s'],1), fm(r['E_barrera_J'],1)))
o.append(r"\bottomrule\end{tabular}")
open('../informe/tabla_dt.tex', 'w', encoding='utf-8').write("\n".join(o))
import numpy as np
e = np.loadtxt('../resultados/barrido_posicion.csv', delimiter=',', skiprows=1)
o = [r"\begin{tabular}{rrrrr}\toprule", r"$y_c$ (m) & $\theta_{\max}^{\rm ROI}$ (K) & $t_{1\,\rm K}$ (s) & $\theta_{\max}^{A}$ (K) & $\theta_{\max}^{B\setminus{\rm ROI}}$ (K) \\ \midrule"]
for r in e:
    o.append("%s & %s & %s & %s & %s \\\\" % (fm(r[0],2), fm(r[1],2), fm(r[2],0), fm(r[3],2), fm(r[4],2)))
o.append(r"\bottomrule\end{tabular}")
open('../informe/tabla_barrido.tex', 'w', encoding='utf-8').write("\n".join(o))
print('ok')
