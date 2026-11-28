from barrera import *
import time
for modo, yc in [('sin',None),('continua',None),('abertura',0.02),('abertura',0.10),('abertura',0.18)]:
    t0=time.time(); S = simular(P0, modo, yc)
    print(modo, yc, 'ROImax=%.3f'%S['roi_max'].max(), 'Amax=%.2f'%S['A_max'].max(),
          't(0.5K)=%.0f'%t_umbral(S,0.5), 't(1K)=%.0f'%t_umbral(S,1.0),
          'bal=%.2e'%abs(S['balance']).max(), 'Ebar=%.3e Eab=%.3e'%(S['E_bar'][-1],S['E_ab'][-1]), '%.1fs'%(time.time()-t0))
