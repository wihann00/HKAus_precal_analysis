from glob import glob
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

import zfit_class


# Full Width Hald Max function for raw data
def FWHM(dt, xr):

    n, xe = np.histogram(dt, bins=50, range=xr)
    cx = 0.5 * (xe[1:] + xe[:-1])

    idx_max = np.argmax(n)
    peak_loc = cx[idx_max]

    # create a spline of x and blue-np.max(blue)/2 
    spline = UnivariateSpline(cx, n-np.max(n)/2, s=0)
    r1, r2 = spline.roots() # find the roots
    FWHM_val = abs(r2-r1)
    
    return peak_loc, FWHM_val

# # Starting time: 16:50 (4:50 PM)
# hours = 16
# minutes = 50

# # Number of 30-minute increments
# increments = 24

# coords = []
# coords_nocolon = []
# # Loop to add 30 minutes each time
# for i in range(increments):
#     coords.append(f"{hours:02}:{minutes:02}")
#     coords_nocolon.append(f"{hours:02}{minutes:02}")
#     minutes += 30  # Add 30 minutes

#     # Adjust minutes and hours using modulo
#     hours = (hours + (minutes // 60)) % 24  # Increment hours when minutes overflow, wrap around 24 hours
#     minutes = minutes % 60  # Wrap minutes around 60

zeniths = [0, 10, 20, 30, 40, 50]
azimuths = [0, 90, 180, 270]
zeniths_rev = zeniths[::-1]
zeniths_rev_neg = [ang*-1 for ang in zeniths_rev[:-1]]
zenith_dict = {0: zeniths, 1: zeniths_rev}
pre_coords = []
full_coords = []
coords=[]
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
        coords.append(str(coord))

mu_array = []
mu_err_array = []
std_array = []
std_err_array = []
lambda_array = []
lambda_err_array = []
coeff_array = []
tts_array = []
raw_FWHM_array = []
sig_yield = []
sig_yield_err = []
bkg_yield = []
bkg_yield_err = []
tot_yield = []
tot_yield_err = []

list_of_outputs = []

inc_bkg = True
xr=[304, 314]

for i, coord in enumerate(pre_coords):
    theta, phi = coord
    print('')
    print('---------------------------------------------------------------')
    # print(f"time: {time}")

    df = pd.read_pickle(f"/data/projects/punim0011/wihann/Deployment/data/picklejar/251210_105254_2/theta{theta}_phi{phi}.pkl")
    df_quer = df.query(f"{xr[0]} < delta30_PulseStart < {xr[1]}")

    data_np = np.array(df_quer.delta30_PulseStart)
    tot_yield.append(data_np.shape[0])
    tot_yield_err.append(np.sqrt(data_np.shape[0]))

    # Get FWHM of raw distribution
    # peak_loc, FWHM_val = FWHM(data_np, xr=xr)
    # raw_FWHM_array.append(FWHM_val)

    zfitter = zfit_class.zfitter(coord, data_np, plotname=f'251210_105254_2/theta{theta}_phi{phi}')
    output = zfitter.fitandplot_emg(inc_bkg=inc_bkg, xr=xr)

    print(output)

    (mu, tts) = (output["mean"], output["FWHM"])

    mu_array.append(mu)
    mu_err_array.append(output['mu_err'])
    std_array.append(output['sigma'])
    std_err_array.append(output['std_err'])
    lambda_array.append(output['lambda'])
    lambda_err_array.append(output['lambd_err'])
    coeff_array.append(output["coeff"])
    tts_array.append(tts)

    sig_yield.append(output["sig_yield"])
    sig_yield_err.append(output['sig_err'])
    if inc_bkg:
        bkg_yield.append(output["bkg_yield"])
        bkg_yield_err.append(output['bkg_err'])

    list_of_outputs.append(output)

sig_yield = np.array(sig_yield)
bkg_yield = np.array(bkg_yield)
tot_yield = np.array(tot_yield)
sig_yield_err = np.array(sig_yield_err)
bkg_yield_err = np.array(bkg_yield_err)
tot_yield_err = np.array(tot_yield_err)

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

# ax1.scatter(coords, mu_array)
# ax2.scatter(coords, std_array)
# ax3.scatter(coords, lambda_array)
# ax4.scatter(coords, coeff_array)

ax1.errorbar(coords, mu_array, yerr=mu_err_array, fmt='o', linestyle='none')
ax2.errorbar(coords, std_array, yerr=std_err_array, fmt='o', linestyle='none')
ax3.errorbar(coords, lambda_array, yerr=lambda_err_array, fmt='o', linestyle='none')
ax4.scatter(coords, coeff_array)

ax1.set_xlabel('time (24hr format)')
ax1.set_ylabel('mean timing offset (ns)')
ax2.set_xlabel('time (24hr format)')
ax2.set_ylabel('timing offset std (ns)')
ax3.set_xlabel('time (24hr format)')
ax3.set_ylabel('lambda')
ax4.set_xlabel('time (24hr format)')
ax4.set_ylabel('bkg coeff')
for ax in [ax1,ax2,ax3,ax4]:
    ax.tick_params(axis='x', labelrotation=45)

plt.savefig('/data/projects/punim0011/wihann/Deployment/figures/fitting/251210_105254_2_params_wide.png')
plt.close();

fig0, ax0 = plt.subplots(1, 1, figsize=(10, 8))

ax0.scatter(coords, np.array(tts_array), label='model')
# ax0.scatter(coords, np.array(raw_FWHM_array), label='raw')
ax0.set_xlabel('time (24hr format)')
ax0.set_ylabel('transit time spread (ns)')
ax0.tick_params(axis='x', labelrotation=45)
ax0.legend()

plt.savefig('/data/projects/punim0011/wihann/Deployment/figures/fitting/251210_105254_2_FWHM_wide.png')
plt.close();

ave_sig = np.mean(sig_yield)
ave_bkg = np.mean(bkg_yield)
ave_tot = np.mean(tot_yield)

fig5, ax5 = plt.subplots(1, 1, figsize=(10, 8))

rel_sig_diff = sig_yield/ave_sig
rel_bkg_diff = bkg_yield/ave_bkg
rel_tot_diff = tot_yield/ave_tot

ave_sig_err = np.sqrt(np.sum(sig_yield_err**2)) / len(sig_yield_err)
rel_sig_diff_err = rel_sig_diff * np.sqrt(
    (sig_yield_err/sig_yield)**2 + 
    (ave_sig_err/ave_sig)**2
)
ave_bkg_err = np.sqrt(np.sum(bkg_yield_err**2)) / len(bkg_yield_err)
rel_bkg_diff_err = rel_bkg_diff * np.sqrt(
    (bkg_yield_err/bkg_yield)**2 + 
    (ave_bkg_err/ave_bkg)**2
)
ave_tot_err = np.sqrt(np.sum(tot_yield_err**2)) / len(tot_yield_err)
rel_tot_diff_err = rel_tot_diff * np.sqrt(
    (tot_yield_err/tot_yield)**2 + 
    (ave_tot_err/ave_tot)**2
)

ax5.errorbar(coords, rel_sig_diff, yerr=rel_sig_diff_err, fmt='o', linestyle='none', label='signal yield')
ax5.errorbar(coords, rel_bkg_diff, yerr=rel_bkg_diff_err, fmt='o', linestyle='none', label='background yield')
ax5.errorbar(coords, rel_tot_diff, yerr=rel_tot_diff_err, fmt='o', linestyle='none', label='total yield')
ax5.axhline(1, linestyle='--', color='red')

ax5.set_xlabel('time (24hr format)')
ax5.set_ylabel('Relative signal yield')
ax5.tick_params(axis='x', labelrotation=45)
ax5.legend()

plt.savefig('/data/projects/punim0011/wihann/Deployment/figures/fitting/251210_105254_2_dt_yields_wide.png')
plt.close();

output_df = pd.DataFrame(list_of_outputs)
output_df.to_pickle("/data/projects/punim0011/wihann/Deployment/data/picklejar/251210_105254_2_wide_outputs.pkl")

# data = {"coord": pre_coords, "mu1": mu1_array, "gain": gain_array, "std1": std_array, "SPE_yield": SPE_yield, "uamp_yield": uamp_yield, "twoPE_yield": twoPE_yield}#, "threePE_yield": threePE_yield}
# df = pd.DataFrame(data)

# df.to_pickle("./Deployment/data/picklejar/251006_112911_ped_fitresults1.pkl")


