from glob import glob
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

import zfit_class

zeniths = [0, 10, 20, 30, 40, 50]
azimuths = [0, 90, 180, 270]
zeniths_rev = zeniths[::-1]
zeniths_rev_neg = [ang*-1 for ang in zeniths_rev[:-1]]
zenith_dict = {0: zeniths, 1: zeniths_rev}
pre_coords = []
full_coords = []
zeroth_scan = False

for i, phi in enumerate(azimuths):
    for theta in zenith_dict[i%2]:

        if theta==0:
            coord = (theta, 0)
            if not zeroth_scan:
                zeroth_scan = True
            else:
                full_coords.append(coord)
                continue

        coord = (theta, phi)
        full_coords.append(coord)
        pre_coords.append(coord)

mu1_array = []
std_array = []
SPE_yield = []
uamp_yield = []
twoPE_yield = []
threePE_yield = []
gain_array = []

npe=2

xr=[1.5, 5]

for coord in pre_coords:
    (theta, phi) = coord

    df = pd.read_pickle(f"/data/projects/punim0011/wihann/Deployment/data/picklejar/251210_105254_1/theta{theta}_phi{phi}.pkl")
    # df_quer = df.query(f"{xr[0]} < PMT_PulseCharge < {xr[1]}")
    df_quer = df.query(f"{xr[0]} < PMT_PulseCharge < {xr[1]} & 300<delta30_PulseStart<320") #251021_124603
    # df_quer = df.query(f"{xr[0]} < PMT_PulseCharge < {xr[1]} & 318<delta30_cfd_PulseStart<328 & PMT_PeakHeight<8")


    data_np = np.array(df_quer.PMT_PulseCharge)
    print(data_np.dtype)

    zfitter = zfit_class.zfitter(coord, data_np, plotname=f'251210_105254_noped/theta{theta}_phi{phi}')
    output = zfitter.fitandplot_charge(inc_bkg=False, inc_ped=False, inc_log=False, inc_uamp=False, xr=xr, npe=npe)
    # print(output)
    e_charge = 1.602e-7 #pC
    Charge_ave = output["mean1"]
    Gain = Charge_ave/e_charge
    print(Charge_ave)
    print(f"Gain = {Gain:.2E}") 

    mu1_array.append(Charge_ave)
    std_array.append(output["sigma1"])
    gain_array.append(Gain)
    SPE_yield.append(output["yield1"])
    # uamp_yield.append(output["yield_uamp"])

    if npe>1:
        twoPE_yield.append(output["yield2"])
    if npe>2:
        threePE_yield.append(output["yield3"])

data = {"coord": pre_coords, "mu1": mu1_array, "gain": gain_array, "std1": std_array, "SPE_yield": SPE_yield, "uamp_yield": uamp_yield, "twoPE_yield": twoPE_yield}#, "threePE_yield": threePE_yield}
df = pd.DataFrame(data)

df.to_pickle("./Deployment/data/picklejar/251210_105254_noped_fitresults.pkl")


