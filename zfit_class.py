#!/usr/bin/env python3
# Author: Wi Han Ng <wihann@student.unimelb.edu.au>


import zfit
from zfit import z
import zfit.z.numpy as znp
import numpy as np
import matplotlib.pyplot as plt
# import mplhep
from scipy.interpolate import UnivariateSpline
import sys
import os
from collections import defaultdict
import tensorflow

# Define Custom PDFs
############################################################################################
class z_emg(zfit.pdf.BasePDF):
    def __init__(self, obs, mu, lambd, sigma, extended=None, norm=None, name=None):
        params = {'mu': mu,
                  'lambd': lambd,
                  'sigma': sigma
                  }
        super().__init__(obs=obs, params=params, extended=extended, norm=norm, name=name)

    def _unnormalized_pdf(self, x):
        x = z.unstack_x(x)
        mu = self.params['mu']
        lambd = self.params['lambd']
        sigma = self.params['sigma']

        # FIND OUT WHAT'S WRONG WITH THIS!! - turn out you need to input a float into z.sqrt()

        a = (mu + (lambd*(sigma**2)) - x) / (z.sqrt(2.0)*sigma)
        b = (2*mu + (lambd*(sigma**2)) - 2*x)

        chunk1 = lambd/2
        chunk2 = z.exp(chunk1*b)
        chunk3 = tensorflow.math.erfc(a)

        return chunk1*chunk2*chunk3

class hor_emg(zfit.pdf.BasePDF):
    def __init__(self, obs, mu, lambd, sigma, gamma, extended=None, norm=None, name=None):
        params = {'mu': mu,
                  'lambd': lambd,
                  'sigma': sigma,
                  'gamma': gamma
                  }
        super().__init__(obs=obs, params=params, extended=extended, norm=norm, name=name)

    def _unnormalized_pdf(self, x):
        x = z.unstack_x(x)
        mu = self.params['mu']
        lambd = self.params['lambd']
        sigma = self.params['sigma']
        gamma = self.params['gamma']

        # FIND OUT WHAT'S WRONG WITH THIS!!

        a = (mu + (lambd*(sigma**2)) - x) / (z.sqrt(2.0)*sigma)
        b = (2*mu + (lambd*(sigma**2)) - 2*x)

        chunk1 = gamma*lambd/2
        chunk2 = z.exp(b)
        chunk3 = tensorflow.math.erfc(a)

        return chunk1*chunk2*chunk3

class zJohnson(zfit.pdf.BasePDF):
    def __init__(self, obs, mu, lambd, gamma, delta, extended=None, norm=None, name=None):
        params = {'mu': mu,
                  'lambd': lambd,
                  'gamma': gamma,
                  'delta': delta
                  }
        super().__init__(obs=obs, params=params, extended=extended, norm=norm, name=name)

    def _unnormalized_pdf(self, x):
        x = z.unstack_x(x)
        mu = self.params['mu']
        lambd = self.params['lambd']
        gamma = self.params['gamma']
        delta = self.params['delta']

        a = (x - mu)/lambd

        chunk1 = delta/(lambd*z.sqrt(2*z.pi))
        chunk2 = 1/z.sqrt(1+a**2)
        chunk3 = z.exp(-0.5*(gamma + delta*z.numpy.arcsinh(a))**2)

        return chunk1*chunk2*chunk3
############################################################################################

class zfitter:

    def __init__(self, coord, data_np, output=defaultdict(), plotname=None):
        self.coord = coord
        self.data_np = data_np
        self.output = defaultdict()
        self.plotname = plotname

    # coord = (sys.argv[1], sys.argv[2])
    # (x_pmt, y_pmt) = coord

    def hist_data(self, data, nbins=50):

        lower, upper = data.data_range.limit1d
        data_np = zfit.run(data.value()[:, 0])

        counts, bin_edges = np.histogram(data_np, nbins, range=(lower, upper))
        bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2

        return counts, bin_centers


    def plot_model(self, model, data, size, ax, scale=1, model_name=None, plot_data=True, comp=False, nbins=50):  # we will use scale later on

        lower, upper = data.data_range.limit1d

        x = znp.linspace(lower, upper, num=1000)  # np.linspace also works
        y = model.pdf(x) * size / nbins * data.data_range.area()
        y *= scale
        if comp==True:
            ax.plot(x, y, '--', label=model_name)
        else:
            ax.plot(x, y, linewidth=3)

        if plot_data:

            counts, bin_centers = self.hist_data(data, nbins=nbins)

            ax.errorbar(bin_centers, counts, yerr = np.sqrt(counts), fmt='ok', label='data')

    def plot_comp_model(self, model, data, size, ax, model_names=None, nbins=50, extra_frac=1):
        # print(model.models)
        for i, (mod, frac) in enumerate(zip(model.pdfs, model.params.values())):
            # print(str(mod))
            model_name = model_names[i]
            if str(mod.name) == 'SumPDF_ext':
                self.plot_comp_model(mod, data, size, ax, model_names=model_name, extra_frac=frac, nbins=nbins)
                continue
            # print(str(frac))
            self.plot_model(mod, data, size, ax, scale=frac*extra_frac, model_name=model_name, plot_data=False, comp=True, nbins=nbins)

    def FWHM_plot(self, model, data, size, make_plot=False, nbins=50, mu_val=None, x_label=""):

        lower, upper = data.data_range.limit1d
        colour_palette = ['#173F5F', '#20639B', '#3CAEA3', '#F6D55C', '#ED553B']

        x = np.linspace(lower, upper, num=1000)
        # print(model.pdf(x))
        y = model.pdf(x) * size / nbins * data.data_range.area()

        idx_max = np.argmax(y)
        peak_loc = x[idx_max]

        # create a spline of x and blue-np.max(blue)/2 
        # print(y)
        spline = UnivariateSpline(x, y-np.max(y)/2, s=0)
        print(spline.roots())
        r1, r2 = spline.roots() # find the roots
        FWHM = abs(r2-r1)
        self.output["FWHM"] = FWHM

        if make_plot:
            fig, ax = plt.subplots(1, 1)
            ax.plot(x, y, color=colour_palette[0])
            if mu_val:
                ax.plot(np.repeat(mu_val, 1000), np.linspace(0, np.max(y)*1.1, 1000), '--', color=colour_palette[1], label='mean={:.2f}'.format(mu_val))
            else:
                ax.plot(np.repeat(peak_loc, 1000), np.linspace(0, np.max(y)*1.1, 1000), '--', color=colour_palette[1], label='peak_loc={:.2f}'.format(peak_loc))

            # ax.axvspan(r1, r2, facecolor=colour_palette[4], alpha=0.75, label=f'FWHM={FWHM:.2f}')# label=f'r1={r1:.2f}; r2={r2:.2f} \n FWHM={FWHM:.2f}')#.format(r1=r1, r2=r2))
            ax.axvspan(r1, r2, facecolor=colour_palette[4], alpha=0.75, label=f'r1={r1:.2f}; r2={r2:.2f} \n FWHM={FWHM:.2f}')#.format(r1=r1, r2=r2))
            ax.legend()
            ax.set_ylim(0, np.max(y)*1.1)
            ax.set_title(f'({self.coord})')
            ax.set_xlabel(x_label)

            fig.tight_layout()

            if self.plotname:
                plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/FWHM/{self.plotname}_FWHM.png')
            else:
                plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/FWHM/{self.coord}_FWHM.png')
            plt.close();

        return peak_loc, FWHM

    def fitandplot_emg(self, inc_bkg=False, xr=[0, 2], nbins=50):

        coord = self.coord
        
        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        mu_naive = self.data_np.mean()
        # print(mu_naive)
        sig_yield_naive = size*0.8
        bkg_yield_naive = size - sig_yield_naive

        # Create parameters for the Gaussians and the polynomial
        # mu = zfit.Parameter(f"mu_{coord}", 1780, 1700, 1900)
        mu = zfit.Parameter(f"mu_{coord}", mu_naive, mu_naive*0.3, mu_naive*1.5)
        lambd = zfit.Parameter(f"lambd_{coord}", 0.1, 0.005, 5)
        sigma = zfit.Parameter(f"sigma_{coord}", 5, 0.2, 50)

        emg = z_emg(obs=obs, mu=mu, lambd=lambd, sigma=sigma)

        coeffs = [zfit.Parameter(f"coeff_{i}_{coord}", 0, -2, 1) for i in range(1)]  # Adjust the range as needed
        # Create a Chebyshev polynomial PDF
        chebyshev = zfit.pdf.Chebyshev(obs=obs, coeffs=coeffs)

        if inc_bkg:

            emg_yield = zfit.Parameter(f'emg_yield_{coord}', sig_yield_naive, sig_yield_naive*0.01, sig_yield_naive*1.5, step_size=1)
            emg_ext = emg.create_extended(emg_yield)
            model_names.append("Exponential Modified Gaussian")
            
            bkg_yield = zfit.Parameter(f'comb_bkg_yield_{coord}', bkg_yield_naive, bkg_yield_naive*0.01, bkg_yield_naive*2.5, step_size=1)
            bkg_ext = chebyshev.create_extended(bkg_yield)
            model_names.append("Chebyshev Background")

            # Create an extended SumPDF for the overall model
            model_ext_sum = zfit.pdf.SumPDF([emg_ext, bkg_ext])

        else:

            # emg_yield = zfit.Parameter(f'emg_yield_{coord}', 5100, 0, 6000, step_size=1)
            emg_yield = zfit.Parameter(f'emg_yield_{coord}', size, 0, size*1.2, step_size=1)
            emg_ext = emg.create_extended(emg_yield)
            model_names.append("Exponential Modified Gaussian")

            model_ext_sum = emg_ext

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)
        # print(model_ext_sum)

        param_hesse = result.hesse()
        # print(param_hesse)

        # Save mean values
        mu_val = zfit.run(mu.value())
        self.output["mean"] = mu_val
        lambd_val = zfit.run(lambd.value())
        self.output["lambda"] = lambd_val
        sigma_val = zfit.run(sigma.value())
        self.output["sigma"] = sigma_val
        samp_mean = mu_val + (1/lambd_val)
        self.output["samp_mean"] = samp_mean
        samp_var = sigma_val**2 + 1/(lambd_val**2)
        self.output["samp_sig"] = np.sqrt(samp_var)
        if inc_bkg:
            self.output['coeff'] = zfit.run(coeffs[0].value())
        mu_error = param_hesse[mu]['error']
        std_error = param_hesse[sigma]['error']
        lambd_error = param_hesse[lambd]['error']
        self.output["mu_err"] = mu_error
        self.output["std_err"] = std_error
        self.output["lambd_err"] = lambd_error

        # Save yield values
        self.output["sig_yield"] = zfit.run(emg_yield.value())
        sig_error = param_hesse[emg_yield]['error']
        self.output["sig_err"] = sig_error
        if inc_bkg:
            self.output["bkg_yield"] = zfit.run(bkg_yield.value())
            bkg_error = param_hesse[bkg_yield]['error']
            self.output["bkg_err"] = bkg_error

        # lower, upper = obs.limits
        # nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names=model_names, nbins=nbins)
        else:
            self.plot_model(model_ext_sum, data, size, ax1, model_names=model_names, nbins=nbins)
            # self.plot_comp_model(model_ext_sum, data, size, ax1)
        
        self.plot_model(model_ext_sum, data, size, ax1, nbins=nbins)

        self.FWHM_plot(model_ext_sum, data, size, make_plot=True, nbins=nbins, x_label="Time (ns)")#, mu_val=mu_val)
        FWHM_val = self.output["FWHM"]

        # Main axis
        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({coord})')

        textstr = '\n'.join((
        r'$\mu=%.2f$' % (mu_val, ),
        r'$\lambda=%.2f$' % (lambd_val, ),
        r'$\sigma=%.2f$' % (sigma_val, ),
        r'sig yield$=%.0f$' % (self.output["sig_yield"], ),
        r'bkg yield$=%.0f$' % (self.output["bkg_yield"], ),
        # r'$Var=%.2f$' % (samp_var, )))
        'FHWM=%.2f' % (FWHM_val, ))) #FWHM

        # textstr = '\n'.join((
        #     r'$m=\mu+\tau=%.2f$' % (samp_mean),
        #     r'$s^2=\sigma^2+\tau^2=%.2f$' % (samp_var)
        # ))

        # these are matplotlib.patch.Patch properties
        props = dict(boxstyle='round', facecolor='white', alpha=0.5)

        # place a text box in upper left in axes coords
        ax1.text(0.7, 0.95, textstr, transform=ax1.transAxes, fontsize=20,
        verticalalignment='top', bbox=props)

        # Pull axis
        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])
        # if (max(pull) < 5) and  (min(pull) > -5):
        #     ax2.set_ylim([-5, 5])
        #     ax2.set_yticks([-5, 0, 5])
        ax2.set_ylim([-5, 5])
        ax2.set_yticks([-5, 0, 5])

        plt.xlabel('Time (ns)', fontsize=20)

        for ax in [ax1, ax2]:
            for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + 
                        ax.get_xticklabels() + ax.get_yticklabels()):
                item.set_fontsize(20)

        fig.tight_layout()
        if self.plotname:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_timing/{self.plotname}.png')
        else:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_timing/{self.coord}_emgfit.png')
        plt.close();

        return self.output

    def fitandplot_emg_sipm(self, inc_bkg=False, xr=[0, 2], nbins=50):

        coord = self.coord
        
        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        mu_naive = self.data_np.mean()
        # print(mu_naive)
        sig_yield_naive = size*0.8
        bkg_yield_naive = size - sig_yield_naive

        # Create parameters for the Gaussians and the polynomial
        # mu = zfit.Parameter(f"mu_{coord}", 1780, 1700, 1900)
        mu = zfit.Parameter(f"mu_{coord}", mu_naive, mu_naive*0.3, mu_naive*1.5)
        lambd = zfit.Parameter(f"lambd_{coord}", 0.1, 0.005, 1)
        sigma = zfit.Parameter(f"sigma_{coord}", 5, 0.2, 50)

        mu0 = zfit.Parameter(f"mu0_{coord}", 98, 97, 105)
        sigma0 = zfit.Parameter(f"sigma0_{coord}", 0.7, 0.1, 10)

        # emg = z_emg(obs=obs, mu=mu, lambd=lambd, sigma=sigma)
        gauss = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=sigma)
        gauss0 = zfit.pdf.Gauss(obs=obs, mu=mu0, sigma=sigma0)

        coeffs = [zfit.Parameter(f"coeff_{i}_{coord}", 0, -1, 1) for i in range(1)]  # Adjust the range as needed
        # Create a Chebyshev polynomial PDF
        chebyshev = zfit.pdf.Chebyshev(obs=obs, coeffs=coeffs)

        models_to_sum = []

        if inc_bkg:

            # emg_yield = zfit.Parameter(f'emg_yield_{coord}', sig_yield_naive, sig_yield_naive*0.01, sig_yield_naive*1.5, step_size=1)
            # emg_ext = emg.create_extended(emg_yield)
            # model_names.append("Exponential Modified Gaussian")
            gauss_yield = zfit.Parameter(f'gauss_yield_{coord}', sig_yield_naive, sig_yield_naive*0.01, sig_yield_naive*1.2, step_size=1)
            gauss_ext = gauss.create_extended(gauss_yield)
            model_names.append("Gaussian")
            
            bkg_yield = zfit.Parameter(f'comb_bkg_yield_{coord}', bkg_yield_naive, bkg_yield_naive*0.01, bkg_yield_naive*2.5, step_size=1)
            bkg_ext = chebyshev.create_extended(bkg_yield)
            model_names.append("Chebyshev Background")

            # Create an extended SumPDF for the overall model
            # models_to_sum.append(emg_ext)
            models_to_sum.append(gauss_ext)
            models_to_sum.append(bkg_ext)

        else:

            # emg_yield = zfit.Parameter(f'emg_yield_{coord}', 5100, 0, 6000, step_size=1)
            emg_yield = zfit.Parameter(f'emg_yield_{coord}', size, 0, size*1.2, step_size=1)
            emg_ext = emg.create_extended(emg_yield)
            model_names.append("Exponential Modified Gaussian")
            models_to_sum.append(emg_ext)
            # model_ext_sum = emg_ext

        gauss0_yield = zfit.Parameter(f'gauss0_yield_{coord}', size*0.1, 0, size*0.9, step_size=1)
        gauss0_ext = gauss0.create_extended(gauss0_yield)
        models_to_sum.append(gauss0_ext)
        model_names.append("Early")

        model_ext_sum = zfit.pdf.SumPDF(models_to_sum)

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)
        # print(model_ext_sum)

        param_hesse = result.hesse()
        # print(param_hesse)

        # Save mean values
        mu_val = zfit.run(mu.value())
        self.output["mean"] = mu_val
        # lambd_val = zfit.run(lambd.value())
        # self.output["lambda"] = lambd_val
        sigma_val = zfit.run(sigma.value())
        self.output["sigma"] = sigma_val
        # samp_mean = mu_val + (1/lambd_val)
        # self.output["samp_mean"] = samp_mean
        # samp_var = sigma_val**2 + 1/(lambd_val**2)
        # self.output["samp_sig"] = np.sqrt(samp_var)
        if inc_bkg:
            self.output['coeff'] = zfit.run(coeffs[0].value())
        mu_error = param_hesse[mu]['error']
        std_error = param_hesse[sigma]['error']
        # lambd_error = param_hesse[lambd]['error']
        self.output["mu_err"] = mu_error
        self.output["std_err"] = std_error
        # self.output["lambd_err"] = lambd_error

        # Save yield values
        self.output["sig_yield"] = zfit.run(gauss_yield.value())+zfit.run(gauss0_yield.value())
        sig_error = param_hesse[gauss_yield]['error']
        self.output["sig_err"] = sig_error
        if inc_bkg:
            self.output["bkg_yield"] = zfit.run(bkg_yield.value())
            bkg_error = param_hesse[bkg_yield]['error']
            self.output["bkg_err"] = bkg_error

        # lower, upper = obs.limits
        # nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names=model_names, nbins=nbins)
        else:
            self.plot_model(model_ext_sum, data, size, ax1, model_names=model_names, nbins=nbins)
            # self.plot_comp_model(model_ext_sum, data, size, ax1)
        
        self.plot_model(model_ext_sum, data, size, ax1, nbins=nbins)

        self.FWHM_plot(model_ext_sum, data, size, make_plot=True, nbins=nbins, x_label="Time (ns)")#, mu_val=mu_val)
        FWHM_val = self.output["FWHM"]

        # Main axis
        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({coord})')

        textstr = '\n'.join((
        r'$\mu=%.2f$' % (mu_val, ),
        # r'$\lambda=%.2f$' % (lambd_val, ),
        r'$\sigma=%.2f$' % (sigma_val, ),
        r'sig yield$=%.0f$' % (self.output["sig_yield"], ),
        r'bkg yield$=%.0f$' % (self.output["bkg_yield"], ),
        # r'$Var=%.2f$' % (samp_var, )))
        'FHWM=%.2f' % (FWHM_val, ))) #FWHM

        # textstr = '\n'.join((
        #     r'$m=\mu+\tau=%.2f$' % (samp_mean),
        #     r'$s^2=\sigma^2+\tau^2=%.2f$' % (samp_var)
        # ))

        # these are matplotlib.patch.Patch properties
        props = dict(boxstyle='round', facecolor='white', alpha=0.5)

        # place a text box in upper left in axes coords
        ax1.text(0.7, 0.95, textstr, transform=ax1.transAxes, fontsize=20,
        verticalalignment='top', bbox=props)

        # Pull axis
        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])
        # if (max(pull) < 5) and  (min(pull) > -5):
        #     ax2.set_ylim([-5, 5])
        #     ax2.set_yticks([-5, 0, 5])
        ax2.set_ylim([-5, 5])
        ax2.set_yticks([-5, 0, 5])

        plt.xlabel('Time (ns)', fontsize=20)

        for ax in [ax1, ax2]:
            for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + 
                        ax.get_xticklabels() + ax.get_yticklabels()):
                item.set_fontsize(20)

        fig.tight_layout()
        if self.plotname:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_timing/{self.plotname}.png')
        else:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_timing/{self.coord}_emgfit.png')
        plt.close();

        return self.output

    def fitandplot_hor_emg(self, inc_bkg=False, xr=[0, 2], nbins=50):
        
        (x_pmt, y_pmt) = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]

        # Create parameters for the Gaussians and the polynomial
        mu = zfit.Parameter(f"mu_{x_pmt}_{y_pmt}", 1780, 1700, 1900)
        lambd = zfit.Parameter(f"lambd_{x_pmt}_{y_pmt}", 0.5, 0.01, 1)
        sigma = zfit.Parameter(f"sigma_{x_pmt}_{y_pmt}", 20, 2, 50)
        gamma = zfit.Parameter(f"gamma_{x_pmt}_{y_pmt}", 200, 10, 1000)

        emg = z_emg(obs=obs, mu=mu, lambd=lambd, sigma=sigma, gamma=gamma)

        coeffs = [zfit.Parameter(f"coeff_{i}_{x_pmt}_{y_pmt}", 0, -1, 1) for i in range(0)]  # Adjust the range as needed
        # Create a Chebyshev polynomial PDF
        chebyshev = zfit.pdf.Chebyshev(obs=obs, coeffs=coeffs)

        if inc_bkg:

            emg_yield = zfit.Parameter(f'emg_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            emg_ext = emg.create_extended(emg_yield)
            
            bkg_yield = zfit.Parameter(f'comb_bkg_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            bkg_ext = chebyshev.create_extended(bkg_yield)

            # Create an extended SumPDF for the overall model
            model_ext_sum = zfit.pdf.SumPDF([emg_ext, bkg_ext])

        else:

            emg_yield = zfit.Parameter(f'emg_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            emg_ext = emg.create_extended(emg_yield)

            model_ext_sum = emg_ext

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)

        # Save mean values
        mu_val = zfit.run(mu.value())
        self.output["mean"] = mu_val
        lambd_val = zfit.run(lambd.value())
        self.output["lambda"] = lambd_val
        sigma_val = zfit.run(sigma.value())
        self.output["sigma"] = sigma_val
        gamma_val = zfit.run(gamma.value())
        self.output["gamma"] = gamma_val

        # Save yield values
        self.output["yield"] = zfit.run(emg_yield.value())
        if inc_bkg:
            self.output["bkg_yield"] = zfit.run(bkg_yield.value())

        # lower, upper = obs.limits
        nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1)
        else:
            self.plot_model(model_ext_sum, data, size, ax1)
            # self.plot_comp_model(model_ext_sum, data, size, ax1)
        
        self.plot_model(model_ext_sum, data, size, ax1)

        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({x_pmt}, {y_pmt})')

        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])

        plt.xlabel('time difference (samples)', fontsize=12)
        plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_dt/x{x_pmt}_y{y_pmt}_horemgfit.png')
        plt.close();

        self.FWHM_plot(model_ext_sum, data, size, make_plot=True, nbins=50, mu_val=mu_val)

    def fitandplot_dt(self, inc_bkg=True, xr=[76.9, 80]):
        (x_pmt, y_pmt) = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]

        # Create parameters for the Gaussians and the polynomial
        mu1 = zfit.Parameter(f"mu1_{x_pmt}_{y_pmt}", 1780, 1750, 1800)
        sigma1 = zfit.Parameter(f"sigma1_{x_pmt}_{y_pmt}", 20, 1, 50)
        gauss1 = zfit.pdf.Gauss(obs=obs, mu=mu1, sigma=sigma1)

        mu2 = zfit.Parameter(f"mu2_{x_pmt}_{y_pmt}", 1800, 1750, 2000)
        sigma2 = zfit.Parameter(f"sigma2_{x_pmt}_{y_pmt}", 20, 1, 100)
        gauss2 = zfit.pdf.Gauss(obs=obs, mu=mu2, sigma=sigma2)

        coeffs = [zfit.Parameter(f"coeff_{i}_{x_pmt}_{y_pmt}", 0, -1, 1) for i in range(0)]  # Adjust the range as needed
        # Create a Chebyshev polynomial PDF
        chebyshev = zfit.pdf.Chebyshev(obs=obs, coeffs=coeffs)

        if inc_bkg:

            # sig_frac = zfit.Parameter(f"sig_frac_{x_pmt}_{y_pmt}", 0.5, 0, 1)
            # # Create a SumPDF for the Gaussian components with a floating fraction
            # gauss_sum = zfit.pdf.SumPDF(pdfs=[gauss1, gauss2], fracs=sig_frac)

            # # Create a SumPDF for the overall model
            # pdfs = [gauss_sum, chebyshev]

            # sig_yield = zfit.Parameter(f'sig_yield_{x_pmt}_{y_pmt}', 100000, 0, 150000, step_size=1)
            # sig_ext = gauss_sum.create_extended(sig_yield)

            # comb_bkg_yield = zfit.Parameter(f'comb_bkg_yield_{x_pmt}_{y_pmt}', 2000, 0, 5000, step_size=1)
            # comb_bkg_ext = chebyshev.create_extended(comb_bkg_yield)

            # # Create an extended SumPDF for the overall model
            # model_ext_sum = zfit.pdf.SumPDF([sig_ext, comb_bkg_ext])

            gauss1_yield = zfit.Parameter(f'gauss1_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            gauss1_ext = gauss1.create_extended(gauss1_yield)

            gauss2_yield = zfit.Parameter(f'gauss2_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            gauss2_ext = gauss2.create_extended(gauss2_yield)

            ################## Change this so the background yield just floats on its own ###########################
            yield_frac = zfit.Parameter(f'yield_frac_{x_pmt}_{y_pmt}', 0.1, 0.01, 0.5, step_size=0.02)
            # yield_frac = 0.1

            def comb_bkg_yield_func(gauss1_yield, gauss2_yield, yield_frac):
                return (gauss1_yield + gauss2_yield) * yield_frac
            
            comb_bkg_yield = zfit.ComposedParameter(f'comb_bkg_yield_{x_pmt}_{y_pmt}', comb_bkg_yield_func, params=[gauss1_yield, gauss2_yield, yield_frac])

            # comb_bkg_yield = zfit.Parameter(f'comb_bkg_yield_{x_pmt}_{y_pmt}', 2000, 0, 10000, step_size=1)
            comb_bkg_ext = chebyshev.create_extended(comb_bkg_yield)

            # Create an extended SumPDF for the overall model
            model_ext_sum = zfit.pdf.SumPDF([gauss1_ext, gauss2_ext, comb_bkg_ext])

        else:

            gauss1_yield = zfit.Parameter(f'gauss1_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            gauss1_ext = gauss1.create_extended(gauss1_yield)

            gauss2_yield = zfit.Parameter(f'gauss2_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
            gauss2_ext = gauss2.create_extended(gauss2_yield)

            model_ext_sum = zfit.pdf.SumPDF([gauss1_ext, gauss2_ext])            

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params) 

        # Save mean values
        mu1_val = zfit.run(mu1.value())
        self.output["mean1"] = mu1_val
        mu2_val = zfit.run(mu2.value())
        self.output["mean2"] = mu2_val
        mu_ave = (mu1_val + mu2_val)/2
        self.output["mean_ave"] = mu_ave

        # Save yield values
        self.output["yield1"] = zfit.run(gauss1_yield.value())
        self.output["yield2"] = zfit.run(gauss2_yield.value())
        self.output["bkg_yield"] = zfit.run(comb_bkg_yield_func(gauss1_yield, gauss2_yield, yield_frac))

        # lower, upper = obs.limits
        nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1)
        else:
            self.plot_comp_model(model_ext_sum, data, size, ax1)
        
        self.plot_model(model_ext_sum, data, size, ax1)

        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({x_pmt}, {y_pmt})')

        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])

        plt.xlabel('time difference (samples)', fontsize=12)
        plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_dt/x{x_pmt}_y{y_pmt}_gaussianfit.png')
        plt.close();

        self.FWHM_plot(model_ext_sum, data, size, make_plot=True, nbins=50, mu_val=mu_ave)

        return self.output
    
    def fitandplot_johnson(self, inc_bkg=False, xr=[0, 2], nbins=50):
        
        (x_pmt, y_pmt) = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        mu_naive = self.data_np.mean()
        # print(mu_naive)
        sig_yield_naive = size*0.8
        bkg_yield_naive = size - sig_yield_naive
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]

        # Create parameters for the Gaussians and the polynomial
        mu = zfit.Parameter(f"mu1_{x_pmt}_{y_pmt}", 1780, 1650, 1800)
        lambd = zfit.Parameter(f"lambd_{x_pmt}_{y_pmt}", 0.22, 0.01, 20)
        gamma = zfit.Parameter(f"gamma_{x_pmt}_{y_pmt}", -2, -5, 5)
        delta = zfit.Parameter(f"delta_{x_pmt}_{y_pmt}", 1, 0.01, 6)

        johnson = zJohnson(obs=obs, mu=mu, lambd=lambd, gamma=gamma, delta=delta)

        johnson_yield = zfit.Parameter(f'gauss1_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
        johnson.set_yield(johnson_yield)

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(johnson, data)
        # nll = zfit.loss.UnbinnedNLL(gauss1, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        self.plot_model(johnson, data, size, ax1, nbins=nbins)
        
        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({x_pmt}, {y_pmt})')
        # ax1.set_yscale('log')

        counts, bin_centers = self.hist_data(data, nbins=nbins)
        y_obs = counts
        y_exp = johnson.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])

        plt.xlabel('Charge (pC)', fontsize=12)
        plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_dt/x{x_pmt}_y{y_pmt}_johnsonfit.png')
        plt.close();

    def fitandplot_charge(self, inc_bkg=False, inc_ped=True, inc_uamp=True, inc_log=True, xr=[76.9, 80], nbins=50, npe=3, ):

        coord = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        int_mean = np.mean(self.data_np)
        # int_mean = 1.8
        int_std = np.std(self.data_np)
        # int_std = 5

        print(f"int_mean: {int_mean}")
        print(f"int_std: {int_std}")

        # Create parameters for the Gaussians and the polynomial

        if inc_ped:
            mu0 = zfit.Parameter(f"mu0_{coord}", 0, -0.15, 0.15)
            sigma0 = zfit.Parameter(f"sigma0_{coord}", 2, 0.01, 10)

        # Declare model Variables
        mu1 = zfit.Parameter(f"mu1_{coord}", int_mean, 0.5*int_mean, 2*int_mean)
        sigma1 = zfit.Parameter(f"sigma1_{coord}", int_std, 0.0001*int_std, 10*int_std)

        if inc_uamp:
            # Build underamplified model
            p_uamp = zfit.Parameter(f"p_uamp_{coord}", 0.01, 0.001, 0.8) # Probability of underamplified pulse

            sf_uamp = zfit.Parameter(f"sf_mu_uamp_{coord}", 0.15, 0.1, 0.5) # Scale factor to get mean underamplified pulse

            def uamp_mean(params):
                return params["sf_uamp"]*params["mu1"]
            
            mu_uamp = zfit.ComposedParameter(f'mu_uamp_{coord}', uamp_mean, params={"sf_uamp": sf_uamp, "mu1": mu1})

            sf_sigma_uamp = zfit.Parameter(f"sf_sigma_uamp_{coord}", 2, 0.3, 10) # Scale factor to get sigma underamplified pulse

            def uamp_std(params):
                return params["sigma1"]*(params["mu_uamp"]/params["mu1"])*params["sf_sigma_uamp"]

            sigma_uamp = zfit.ComposedParameter(f"sigma_1pe_uamp_{coord}", uamp_std, params={"sigma1": sigma1, "mu_uamp": mu_uamp, "mu1": mu1, "sf_sigma_uamp": sf_sigma_uamp})

        # p_uamp = zfit.Parameter("p_uamp", 0.3, 0.0, 0.4) # Probability of underamplified pulse
        #declare coefficients
        # c_1pe_full = RooFormulaVar("c_1pe_full", "1 - p_uamp",  RooArgList(p_uamp))
        # c_1pe_uamp = RooFormulaVar("c_1pe_uamp", "p_uamp",      RooArgList(p_uamp))


        # Build response model
        ##########################################################
        if npe > 1:

            def twope_mean(mu1):
                return 2*mu1
            
            def twope_sigma(sigma1):
                return np.sqrt(2)*sigma1
                
            mu2 = zfit.ComposedParameter(f'mu2_{coord}', twope_mean, params=[mu1])
            sigma2 = zfit.ComposedParameter(f'sigma2_{coord}', twope_sigma, params=[sigma1])

        if npe > 2:

            def threepe_mean(mu1):
                return 3*mu1
            
            def threepe_sigma(sigma1):
                return np.sqrt(3)*sigma1
                
            mu3 = zfit.ComposedParameter(f'mu3_{coord}', threepe_mean, params=[mu1])
            sigma3 = zfit.ComposedParameter(f'sigma3_{coord}', threepe_sigma, params=[sigma1])

        models_to_sum = []

        if inc_ped:
            gauss0 = zfit.pdf.Gauss(obs=obs, mu=mu0, sigma=sigma0)
            gauss0_yield = zfit.Parameter(f'gauss0_yield_{coord}', size*0.5, 0, size*0.9, step_size=1)
            gauss0_ext = gauss0.create_extended(gauss0_yield)
            models_to_sum.append(gauss0_ext)
            model_names.append("Pedestal")

        # Declare gaussians (fully amplified)
        gauss1 = zfit.pdf.Gauss(obs=obs, mu=mu1, sigma=sigma1)
        gauss1_yield = zfit.Parameter(f'gauss1_yield_{coord}', size*0.3, 0, size, step_size=1)
        gauss1_ext = gauss1.create_extended(gauss1_yield)
        models_to_sum.append(gauss1_ext)
        model_names.append(["1PE"])

        # if inc_uamp:
        #     gauss_uamp = zfit.pdf.Gauss(obs=obs, mu=mu_uamp, sigma=sigma_uamp)
        #     model_1pe = zfit.pdf.SumPDF(pdfs=[gauss_uamp, gauss1], fracs=p_uamp)
        #     model_names.append(["Under Amplified", "1PE"])
        # else:
        #     model_1pe = gauss1
        #     model_names.append(["1PE"])

        # model_1pe_yield = zfit.Parameter(f'model_1pe_yield_{coord}', size*0.3, 0, size*0.8, step_size=1)
        # model_1pe_ext = model_1pe.create_extended(model_1pe_yield)
        # models_to_sum.append(model_1pe_ext)

        if inc_uamp:

            def uamp_yield(params):
                return params["p_uamp"] * params["gauss1_yield"]

            gauss_uamp = zfit.pdf.Gauss(obs=obs, mu=mu_uamp, sigma=sigma_uamp)
            gauss_uamp_yield = zfit.ComposedParameter(f"gauss_uamp_yield_{coord}", uamp_yield, params={"p_uamp": p_uamp, "gauss1_yield": gauss1_yield})
            gauss_uamp_ext = gauss_uamp.create_extended(gauss_uamp_yield)
            models_to_sum.append(gauss_uamp_ext)
            model_names.append(["Under Amplified"])

        if npe > 1:

            gauss2 = zfit.pdf.Gauss(obs=obs, mu=mu2, sigma=sigma2)

            gauss2_yield = zfit.Parameter(f'gauss2_yield_{coord}', size*0.1, 0, size*0.4, step_size=1)
            gauss2_ext = gauss2.create_extended(gauss2_yield)
            models_to_sum.append(gauss2_ext)
            model_names.append("2PE")

        if npe > 2:

            gauss3 = zfit.pdf.Gauss(obs=obs, mu=mu3, sigma=sigma3)

            gauss3_yield = zfit.Parameter(f'gauss3_yield_{coord}', size*0.1, 0, size*0.4, step_size=1)
            gauss3_ext = gauss3.create_extended(gauss3_yield)
            models_to_sum.append(gauss3_ext)
            model_names.append("3PE")

        # Create an extended SumPDF for the overall model
        model_ext_sum = zfit.pdf.SumPDF(models_to_sum)

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)

        # Get parameter errors
        param_hesse = result.hesse()
        # param_errors, _ = result.errors()
        # print("Hesse errors:", hesse_errors)
        # print("Minos errors:", param_errors)
        # print(f"param error:{param_errors}")
        # print(f"Error for mu: lower={param_errors[mu0]['lower']}, upper={param_errors[mu0]['upper']}")

        # Save mean and yield values
        if inc_ped:
            mu0_val = zfit.run(mu0.value())
            self.output["mean0"] = mu0_val
            self.output["yield0"] = zfit.run(gauss0_yield.value())

        mu1_val = zfit.run(mu1.value())
        sigma1_val = zfit.run(sigma1.value())
        self.output["mean1"] = mu1_val
        self.output["sigma1"] = sigma1_val
        self.output["yield1"] = zfit.run(gauss1_yield.value())
        # self.output["yield1"] = zfit.run(model_1pe_yield.value())
        # self.output["yield_uamp"] = zfit.run(gauss_uamp_yield.value())

        if npe > 1:
            mu2_val = zfit.run(mu2.value())
            self.output["mean2"] = mu2_val
            self.output["yield2"] = zfit.run(gauss2_yield.value())
        if npe > 2:
            mu3_val = zfit.run(mu3.value())
            self.output["mean3"] = mu3_val
            self.output["yield3"] = zfit.run(gauss3_yield.value())

        # lower, upper = obs.limits
        nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names)
        else:
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names)
        
        self.plot_model(model_ext_sum, data, size, ax1)

        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        # ax1.set_title(f'({coord})')
        ax1.legend(prop={'size': 20})
        # ax1.set_yscale('log')

        e_charge = 1.602e-7 #pC
        Gain = mu1_val/e_charge
        # ax1.text(1, 1, f'Gain={Gain}', fontsize=20)

        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])
        if (max(pull) < 5) and  (min(pull) > -5):
            ax2.set_ylim([-5, 5])
            ax2.set_yticks([-5, 0, 5])

        plt.xlabel('Charge (pC)', fontsize=20)

        for ax in [ax1, ax2]:
            for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + 
                        ax.get_xticklabels() + ax.get_yticklabels()):
                item.set_fontsize(20)

        fig.tight_layout()
        if self.plotname:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}.png')
            if inc_log:
                ax1.set_yscale('log')
                ax1.set_ylim(1e0, 1e5)
                plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}_log.png')
        else:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{coord}_chargefit.png')
        plt.close();

        return self.output

    def fitandplot_charge_full(self, inc_bkg=False, inc_ped=True, inc_uamp=True, inc_log=True, xr=[76.9, 80], nbins=50, npe=3, ):
        (x_pmt, y_pmt) = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        int_mean = np.mean(self.data_np)
        # int_mean = 2
        int_std = np.std(self.data_np)
        # int_std = 5

        print(f"int_mean: {int_mean}")
        print(f"int_std: {int_std}")

        # Create parameters for the Gaussians and the polynomial

        if inc_ped:
            mu0 = zfit.Parameter(f"mu0_{x_pmt}_{y_pmt}", 0, -0.1, 0.1)
            sigma0 = zfit.Parameter(f"sigma0_{x_pmt}_{y_pmt}", 2, 0.01, 10)

        # Declare model Variables
        mu1 = zfit.Parameter(f"mu1_{x_pmt}_{y_pmt}", int_mean, 0.6*int_mean, 2*int_mean)
        sigma1 = zfit.Parameter(f"sigma1_{x_pmt}_{y_pmt}", int_std, 0.0001*int_std, 10*int_std)

        if inc_uamp:
            # Build underamplified model
            p_uamp = zfit.Parameter(f"p_uamp_{x_pmt}_{y_pmt}", 0.01, 0.001, 0.8) # Probability of underamplified pulse

            sf_uamp = zfit.Parameter(f"sf_mu_uamp_{x_pmt}_{y_pmt}", 0.05, 0.01, 0.4) # Scale factor to get mean underamplified pulse

            def uamp_mean(params):
                return params["sf_uamp"]*params["mu1"]
            
            mu_uamp = zfit.ComposedParameter(f'mu_uamp_{x_pmt}_{y_pmt}', uamp_mean, params={"sf_uamp": sf_uamp, "mu1": mu1})

            sf_sigma_uamp = zfit.Parameter(f"sf_sigma_uamp_{x_pmt}_{y_pmt}", 1, 0.5, 2.5) # Scale factor to get sigma underamplified pulse

            def uamp_std(params):
                return params["sigma1"]*(params["mu_uamp"]/params["mu1"])*params["sf_sigma_uamp"]

            sigma_uamp = zfit.ComposedParameter(f"sigma_1pe_uamp_{x_pmt}_{y_pmt}", uamp_std, params={"sigma1": sigma1, "mu_uamp": mu_uamp, "mu1": mu1, "sf_sigma_uamp": sf_sigma_uamp})

        # p_uamp = zfit.Parameter("p_uamp", 0.3, 0.0, 0.4) # Probability of underamplified pulse
        #declare coefficients
        # c_1pe_full = RooFormulaVar("c_1pe_full", "1 - p_uamp",  RooArgList(p_uamp))
        # c_1pe_uamp = RooFormulaVar("c_1pe_uamp", "p_uamp",      RooArgList(p_uamp))


        # Build response model
        ##########################################################
        if npe > 1:

            def twope_mean(mu1):
                return 2*mu1
            
            def twope_sigma(sigma1):
                return np.sqrt(2)*sigma1
                
            mu2 = zfit.ComposedParameter(f'mu2_{x_pmt}_{y_pmt}', twope_mean, params=[mu1])
            sigma2 = zfit.ComposedParameter(f'sigma2_{x_pmt}_{y_pmt}', twope_sigma, params=[sigma1])

        if npe > 2:

            def threepe_mean(mu1):
                return 3*mu1
            
            def threepe_sigma(sigma1):
                return np.sqrt(3)*sigma1
                
            mu3 = zfit.ComposedParameter(f'mu3_{x_pmt}_{y_pmt}', threepe_mean, params=[mu1])
            sigma3 = zfit.ComposedParameter(f'sigma3_{x_pmt}_{y_pmt}', threepe_sigma, params=[sigma1])

        models_to_sum = []

        if inc_ped:
            gauss0 = zfit.pdf.Gauss(obs=obs, mu=mu0, sigma=sigma0)
            gauss0_yield = zfit.Parameter(f'gauss0_yield_{x_pmt}_{y_pmt}', size*0.5, 0, size*0.9, step_size=1)
            gauss0_ext = gauss0.create_extended(gauss0_yield)
            models_to_sum.append(gauss0_ext)
            model_names.append("Pedestal")

        # Declare gaussians (fully amplified)
        gauss1 = zfit.pdf.Gauss(obs=obs, mu=mu1, sigma=sigma1)
        # gauss1_yield = zfit.Parameter(f'gauss1_yield_{x_pmt}_{y_pmt}', size*0.3, 0, size*0.8, step_size=1)
        # gauss1_ext = gauss1.create_extended(gauss1_yield)
        # models_to_sum.append(gauss1_ext)

        if inc_uamp:
            gauss_uamp = zfit.pdf.Gauss(obs=obs, mu=mu_uamp, sigma=sigma_uamp)
            model_1pe = zfit.pdf.SumPDF(pdfs=[gauss_uamp, gauss1], fracs=p_uamp)
            model_names.append(["Under Amplified", "1PE"])
        else:
            model_1pe = gauss1
            model_names.append(["1PE"])

        model_1pe_yield = zfit.Parameter(f'model_1pe_yield_{x_pmt}_{y_pmt}', size*0.3, 0, size*0.8, step_size=1)
        model_1pe_ext = model_1pe.create_extended(model_1pe_yield)
        models_to_sum.append(model_1pe_ext)
        

        # def uamp_yield(params):
        #     return params["p_uamp"] * params["gauss1_yield"]

        # gauss_uamp = zfit.pdf.Gauss(obs=obs, mu=mu_uamp, sigma=sigma_uamp)
        # gauss_uamp_yield = zfit.ComposedParameter(f"gauss_uamp_yield_{x_pmt}_{y_pmt}", uamp_yield, params={"p_uamp": p_uamp, "gauss1_yield": gauss1_yield})
        # gauss_uamp_ext = gauss_uamp.create_extended(gauss_uamp_yield)
        # models_to_sum.append(gauss_uamp_ext)

        if npe > 1:

            gauss2 = zfit.pdf.Gauss(obs=obs, mu=mu2, sigma=sigma2)

            gauss2_yield = zfit.Parameter(f'gauss2_yield_{x_pmt}_{y_pmt}', size*0.1, 0, size*0.4, step_size=1)
            gauss2_ext = gauss2.create_extended(gauss2_yield)
            models_to_sum.append(gauss2_ext)
            model_names.append("2PE")

        if npe > 2:

            gauss3 = zfit.pdf.Gauss(obs=obs, mu=mu3, sigma=sigma3)

            gauss3_yield = zfit.Parameter(f'gauss3_yield_{x_pmt}_{y_pmt}', size*0.1, 0, size*0.4, step_size=1)
            gauss3_ext = gauss3.create_extended(gauss3_yield)
            models_to_sum.append(gauss3_ext)
            model_names.append("3PE")

        # Create an extended SumPDF for the overall model
        model_ext_sum = zfit.pdf.SumPDF(models_to_sum)

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params)

        # Get parameter errors
        # hesse_errors = result.hesse()
        # param_errors, _ = result.errors()
        # print("Hesse errors:", hesse_errors)
        # print("Minos errors:", param_errors)

        # Save mean and yield values
        if inc_ped:
            mu0_val = zfit.run(mu0.value())
            self.output["mean0"] = mu0_val
            self.output["yield0"] = zfit.run(gauss0_yield.value())

        mu1_val = zfit.run(mu1.value())
        self.output["mean1"] = mu1_val
        # self.output["yield1"] = zfit.run(gauss1_yield.value())
        self.output["yield1"] = zfit.run(model_1pe_yield.value())

        if npe > 1:
            mu2_val = zfit.run(mu2.value())
            self.output["mean2"] = mu2_val
            self.output["yield2"] = zfit.run(gauss2_yield.value())
        if npe > 2:
            mu3_val = zfit.run(mu3.value())
            self.output["mean3"] = mu3_val
            self.output["yield3"] = zfit.run(gauss3_yield.value())

        # lower, upper = obs.limits
        nbins=50

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names)
        else:
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names)
        
        self.plot_model(model_ext_sum, data, size, ax1)

        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'({x_pmt}, {y_pmt})')
        ax1.legend(prop={'size': 20})
        # ax1.set_yscale('log')

        counts, bin_centers = self.hist_data(data)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])
        if (max(pull) < 5) and  (min(pull) > -5):
            ax2.set_ylim([-5, 5])
            ax2.set_yticks([-5, 0, 5])

        plt.xlabel('Charge (pC)', fontsize=20)

        for ax in [ax1, ax2]:
            for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + 
                        ax.get_xticklabels() + ax.get_yticklabels()):
                item.set_fontsize(20)

        fig.tight_layout()
        if self.plotname:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}.png')
            if inc_log:
                ax1.set_yscale('log')
                ax1.set_ylim(1e0, 1e5)
                plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}_log.png')
        else:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/x{x_pmt}_y{y_pmt}_chargefit.png')
        plt.close();

        return self.output
    
    def fitandplot_charge_sipm(self, inc_bkg=False, inc_ped=True, inc_uamp=True, inc_log=True, xr=[76.9, 80], nbins=50, npe=3, ):
        coord = self.coord

        # Create space for variables and data
        obs = zfit.Space('x', limits=(xr[0], xr[1]))
        # Create a histogram using NumPy data
        # data_np = np.load(f"/home/wihann/raid_drive/wihann/Spartan_analysis/analysis/dt_npy/dt_x{x_pmt}_y{y_pmt}.npy")

        data = zfit.Data.from_numpy(obs=obs, array=self.data_np)
        size = self.data_np.shape[0]
        model_names = []

        # int_mean = np.mean(self.data_np)
        int_mean = 8
        # int_std = np.std(self.data_np)
        int_std = 5

        sig_yield_naive = size*0.8
        bkg_yield_naive = size - sig_yield_naive

        print(f"int_mean: {int_mean}")
        print(f"int_std: {int_std}")

        # Create parameters for the Gaussians and the polynomial

        if inc_ped:
            mu0 = zfit.Parameter(f"mu0_{coord}", 0, -20, 20)
            sigma0 = zfit.Parameter(f"sigma0_{coord}", 2, 0.1, 10)

        # Declare model Variables
        mu1 = zfit.Parameter(f"mu1_{coord}", int_mean, 0.9*int_mean, 1.5*int_mean)
        sigma1 = zfit.Parameter(f"sigma1_{coord}", 0.1*int_std, 0.0001*int_std, 1.1*int_std)


        # Build underamplified model
        p_uamp = zfit.Parameter(f"p_uamp_{coord}", 0.3, 0.001, 0.4) # Probability of underamplified pulse

        sf_uamp = zfit.Parameter(f"sf_mu_uamp_{coord}", 0.3, 0.1, 0.9) # Scale factor to get mean underamplified pulse

        def uamp_mean(params):
            return params["sf_uamp"]*params["mu1"]
        
        mu_uamp = zfit.ComposedParameter(f'mu_uamp_{coord}', uamp_mean, params={"sf_uamp": sf_uamp, "mu1": mu1})

        sf_sigma_uamp = zfit.Parameter(f"sf_sigma_uamp_{coord}", 1, 0.8, 20) # Scale factor to get sigma underamplified pulse

        def uamp_std(params):
            return params["sigma1"]*(params["mu_uamp"]/params["mu1"])*params["sf_sigma_uamp"]

        sigma_uamp = zfit.ComposedParameter(f"sigma_1pe_uamp_{coord}", uamp_std, params={"sigma1": sigma1, "mu_uamp": mu_uamp, "mu1": mu1, "sf_sigma_uamp": sf_sigma_uamp})

        # p_uamp = zfit.Parameter("p_uamp", 0.3, 0.0, 0.4) # Probability of underamplified pulse
        #declare coefficients
        # c_1pe_full = RooFormulaVar("c_1pe_full", "1 - p_uamp",  RooArgList(p_uamp))
        # c_1pe_uamp = RooFormulaVar("c_1pe_uamp", "p_uamp",      RooArgList(p_uamp))


        # Build response model
        ##########################################################

        def xpe_mean(x, mu1):
            return x*mu1

        def xpe_shift(x, mu_s, mu1):
            return ((x-1)*mu_s)+mu1

        def xpe_sigma(x, sigma1):
            return np.sqrt(x)*sigma1

        mu_shift_val = zfit.Parameter(f"mu_shift_val_{coord}", int_mean, 0.8*int_mean, 1.2*int_mean)

        xpe_dict = {}

        for i in range(npe+1):
            if i == 0 or i == 1:
                continue

            xpe_dict[f'mu{i}'] = zfit.ComposedParameter(f'mu{i}_{coord}', xpe_shift, params=[i, mu_shift_val, mu1])
            # xpe_dict[f'mu{i}'] = zfit.ComposedParameter(f'mu{i}_{coord}', xpe_mean, params=[i, mu1])
            xpe_dict[f'sigma{i}'] = zfit.ComposedParameter(f'sigma{i}_{coord}', xpe_sigma, params=[i, sigma1])

        models_to_sum = []

        if inc_ped:
            gauss0 = zfit.pdf.Gauss(obs=obs, mu=mu0, sigma=sigma0)
            gauss0_yield = zfit.Parameter(f'gauss0_yield_{coord}', size*0.5, 0, size*0.9, step_size=1)
            gauss0_ext = gauss0.create_extended(gauss0_yield)
            models_to_sum.append(gauss0_ext)
            model_names.append("Pedestal")

        # Declare gaussians (fully amplified)
        gauss1 = zfit.pdf.Gauss(obs=obs, mu=mu1, sigma=sigma1)
        # gauss1_yield = zfit.Parameter(f'gauss1_yield_{coord}', size*0.3, 0, size*0.8, step_size=1)
        # gauss1_ext = gauss1.create_extended(gauss1_yield)
        # models_to_sum.append(gauss1_ext)

        if inc_uamp:
            gauss_uamp = zfit.pdf.Gauss(obs=obs, mu=mu_uamp, sigma=sigma_uamp)
            model_1pe = zfit.pdf.SumPDF(pdfs=[gauss_uamp, gauss1], fracs=p_uamp)
            model_names.append(["Under Amplified", "1PE"])
        else:
            model_1pe = gauss1
            model_names.append("1PE")

        model_1pe_yield = zfit.Parameter(f'model_1pe_yield_{coord}', size*0.3, 0, size*0.8, step_size=1)
        model_1pe_ext = model_1pe.create_extended(model_1pe_yield)
        models_to_sum.append(model_1pe_ext)
        

        for i in range(npe+1):
            if i == 0 or i == 1:
                continue

            xpe_dict[f'gauss{i}'] = zfit.pdf.Gauss(obs=obs, mu=xpe_dict[f'mu{i}'], sigma=xpe_dict[f'sigma{i}'])
            xpe_dict[f'gauss{i}_yield'] = zfit.Parameter(f'gauss{i}_yield_{coord}', size*0.1, 0, size*0.4, step_size=1)
            xpe_dict[f'gauss{i}_ext'] = xpe_dict[f'gauss{i}'].create_extended(xpe_dict[f'gauss{i}_yield'])
            models_to_sum.append(xpe_dict[f'gauss{i}_ext'])
            model_names.append(f"{i}PE")

        if inc_bkg:

            coeffs = [zfit.Parameter(f"coeff_{i}_{coord}", 0, -5, 5) for i in range(1)]  # Adjust the range as needed
            # Create a Chebyshev polynomial PDF
            chebyshev = zfit.pdf.Chebyshev(obs=obs, coeffs=coeffs)
            
            bkg_yield = zfit.Parameter(f'comb_bkg_yield_{coord}', bkg_yield_naive, bkg_yield_naive*0.01, bkg_yield_naive*1.5, step_size=1)
            bkg_ext = chebyshev.create_extended(bkg_yield)
            model_names.append("Chebyshev Background")

            models_to_sum.append(bkg_ext)

        # else:

        #     # emg_yield = zfit.Parameter(f'emg_yield_{x_pmt}_{y_pmt}', 5100, 0, 6000, step_size=1)
        #     emg_yield = zfit.Parameter(f'emg_yield_{x_pmt}_{y_pmt}', size, 0, size*1.2, step_size=1)
        #     emg_ext = emg.create_extended(emg_yield)
        #     model_names.append("Exponential Modified Gaussian")

        #     model_ext_sum = emg_ext

        # Create an extended SumPDF for the overall model
        model_ext_sum = zfit.pdf.SumPDF(models_to_sum)

        # Create a NLL (negative log likelihood) object
        nll = zfit.loss.ExtendedUnbinnedNLL(model_ext_sum, data)

        # Create a minimizer
        minimizer = zfit.minimize.Minuit()

        # Perform the fit
        result = minimizer.minimize(nll)
        print(result.params) 

        # Save mean and yield values
        if inc_ped:
            mu0_val = zfit.run(mu0.value())
            self.output["mean0"] = mu0_val
            self.output["yield0"] = zfit.run(gauss0_yield.value())

        mu1_val = zfit.run(mu1.value())
        self.output["mean1"] = mu1_val
        # self.output["yield1"] = zfit.run(gauss1_yield.value())
        self.output["yield1"] = zfit.run(model_1pe_yield.value())

        for i in range(npe+1):
            if i == 0 or i == 1:
                continue
            xpe_dict[f'mu{i}_val'] = zfit.run(xpe_dict[f'mu{i}'].value())
            self.output[f"mean{i}"] = xpe_dict[f'mu{i}_val']
            self.output[f"yield{i}"] = zfit.run(xpe_dict[f'gauss{i}_yield'].value())

        fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [4, 1]}, figsize=(10, 10))

        if inc_bkg:
            # self.plot_comp_model(sig_ext, data, size, ax1)
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names, nbins=nbins)
        else:
            self.plot_comp_model(model_ext_sum, data, size, ax1, model_names, nbins=nbins)
        
        self.plot_model(model_ext_sum, data, size, ax1, nbins=nbins)

        ax1.set_ylabel(f'Events', loc='top', fontsize=12)
        ax1.set_xlim([xr[0], xr[1]])
        ax1.set_title(f'{coord}')
        ax1.legend(prop={'size': 20})
        
        # ax1.set_yscale('log')

        counts, bin_centers = self.hist_data(data, nbins)
        y_obs = counts
        y_exp = model_ext_sum.pdf(bin_centers) * size / nbins * data.data_range.area()

        resid = y_obs - y_exp
        pull = resid/np.sqrt(counts)

        ax2.plot(np.linspace(xr[0], xr[1], 500), np.zeros(500), '--', color='black')
        ax2.errorbar(bin_centers, pull, fmt='ok')
        ax2.set_ylabel(f'Pull', fontsize=12)
        ax2.set_xlim([xr[0], xr[1]])
        if (max(pull) < 5) and  (min(pull) > -5):
            ax2.set_ylim([-5, 5])
            ax2.set_yticks([-5, 0, 5])

        plt.xlabel('Charge (pC)', fontsize=20)

        for ax in [ax1, ax2]:
            for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + 
                        ax.get_xticklabels() + ax.get_yticklabels()):
                item.set_fontsize(20)

        fig.tight_layout()
        if self.plotname:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}.png')
            if inc_log:
                ax1.set_yscale('log')
                ax1.set_ylim(1e0, 1e5)
                plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{self.plotname}_log.png')
        else:
            plt.savefig(f'/data/projects/punim0011/wihann/Deployment/figures/fitting/pdf_fits_charge/{coord}_chargefit.png')
        plt.close();

        return self.output