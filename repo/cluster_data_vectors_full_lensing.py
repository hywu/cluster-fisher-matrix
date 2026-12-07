#!/usr/bin/env python
import numpy as np
#import matplotlib.pyplot as plt

from colossus.cosmology import cosmology
from colossus.lss import mass_function

from scipy.interpolate import interp1d
from scipy.special import erfc

from scipy.interpolate import CubicSpline

from colossus.halo import profile_nfw
from colossus.halo import concentration

class ClusterDataVectorsFullLensing(object):
    def __init__(self, para, area):
        lnsigma8, lnOmegaM, *knot_parameters = para
        self.n_knots = int(len(knot_parameters)/2+1e-4)
        
        self.sigma8 = np.exp(lnsigma8)
        self.OmegaM = np.exp(lnOmegaM)
        self.mor_knots = knot_parameters[self.n_knots:]
        self.scatter_knots = knot_parameters[:self.n_knots]

        ## To25 scaling relation parameters        
        self.lnlam0 = 3.874
        self.A_lnlam = 0.903
        self.B_lnlam = 0.163
        self.sig_lnlam = 0.238
                
        self.zmin = 0.2
        self.zmax = 0.3
        self.area = area
        self.redshift = 0.5 * (self.zmin + self.zmax)

    def lnlambda_lnM(self, lnM): # To25
        self.Mpivot = 4e14/0.7
        lnMpivot_Msun = np.log(self.Mpivot)
        return self.lnlam0 + self.A_lnlam * (lnM - lnMpivot_Msun) + self.B_lnlam * np.log((1+self.redshift)/1.45)

    def sigma_lambda(self, lnM):  # To25
        lam = np.exp(self.lnlambda_lnM(lnM))
        sigma_sqr = self.sig_lnlam**2 + (lam - 1)/lam**2
        sigma_sqr[sigma_sqr < 1e-4] = 1e-4
        return np.sqrt(sigma_sqr)

    def spline_scatter(self, lnM):
        lnM_knots = np.linspace(np.log(1e13), np.log(1e15), self.n_knots)
        spline = CubicSpline(lnM_knots, self.scatter_knots, \
                             bc_type="natural", extrapolate=True)
        return spline(lnM)
    
    def spline_mor(self, lnM):
        lnM_knots = np.linspace(np.log(1e13), np.log(1e15), self.n_knots)
        spline = CubicSpline(lnM_knots, self.mor_knots, \
                             bc_type="natural", extrapolate=True)
        return spline(lnM)


    def Nc_given_edges(self, lambda_min, lambda_max):
        my_params = {'flat': True, 'H0': 67.3, 'Om0': self.OmegaM, 'Ob0': 0.0494, 'sigma8': self.sigma8, 'ns': 0.966}
        cosmology.addCosmology('mycosmo', my_params)
        self.cosmo = cosmology.setCosmology('mycosmo') # need to do this every time before HMF

        fsky = self.area / 41253.
        # Colossus comoving dist is in Mpc/h
        self.vol = (4 * np.pi/3) * (self.cosmo.comovingDistance(z_min=0, z_max=self.zmax)**3 - self.cosmo.comovingDistance(z_min=0, z_max=self.zmin)**3) * fsky

        lnM_arr = np.linspace(np.log(1e11), np.log(1e15), 500)
        M_arr = np.exp(lnM_arr)
        mfunc_200m = mass_function.massFunction(M_arr, self.redshift,q_out='dndlnM', mdef = '200m', model = 'tinker08')

        perturb_mor = self.spline_mor(lnM_arr)
        perturb_scatter = self.spline_scatter(lnM_arr)
        lnlambda_mean = self.lnlambda_lnM(lnM_arr) * (1+perturb_mor)
        sigma_lambda = self.sigma_lambda(lnM_arr) * (1+perturb_scatter)

        x_lo = (np.log(lambda_min) - lnlambda_mean)/np.sqrt(2.)/sigma_lambda
        x_hi = (np.log(lambda_max) - lnlambda_mean)/np.sqrt(2.)/sigma_lambda
        selection = 0.5*erfc(x_lo) - 0.5*erfc(x_hi)
        Nc = np.trapz(mfunc_200m * selection, lnM_arr) * self.vol
        return Nc

    def DS_given_bin(self, lambda_min, lambda_max):
        my_params = {'flat': True, 'H0': 67.3, 'Om0': self.OmegaM, 'Ob0': 0.0494, 'sigma8': self.sigma8, 'ns': 0.966}
        cosmology.addCosmology('mycosmo', my_params)
        self.cosmo = cosmology.setCosmology('mycosmo')

        lnM_arr = np.linspace(np.log(1e11), np.log(1e15), 100)
        M_arr = np.exp(lnM_arr)
        mfunc_200m = mass_function.massFunction(M_arr, self.redshift, q_out='dndlnM', mdef = '200m', model = 'tinker08')

        perturb_mor = self.spline_mor(lnM_arr)
        perturb_scatter = self.spline_scatter(lnM_arr)
        lnlambda_mean = self.lnlambda_lnM(lnM_arr) * (1+perturb_mor)
        sigma_lambda = self.sigma_lambda(lnM_arr) * (1+perturb_scatter)

        x_lo = (np.log(lambda_min) - lnlambda_mean)/np.sqrt(2.)/sigma_lambda
        x_hi = (np.log(lambda_max) - lnlambda_mean)/np.sqrt(2.)/sigma_lambda
        selection = 0.5*erfc(x_lo) - 0.5*erfc(x_hi)
        nc = np.trapz(mfunc_200m * selection, lnM_arr) 

        rp_hiMpc_edges = np.geomspace(0.03, 30, 16)[-12:]
        rp_hiMpc = np.sqrt(rp_hiMpc_edges[:-1] * rp_hiMpc_edges[1:]) 
        #print('len(rp_hiMpc)', len(rp_hiMpc))
        # 1-halo for now # unit incorrect TODO
        rp_hikpc = rp_hiMpc * 1e3 # Colossus uses kpc/h
        nM = len(lnM_arr)
        nrp = len(rp_hiMpc)

        DS_mass_radius = np.zeros([nM, nrp])
        for iM, lnM in enumerate(lnM_arr):
            M = np.exp(lnM)
            c = concentration.concentration(M, z=self.redshift, mdef='200m', model='bhattacharya13')
            profile = profile_nfw.NFWProfile(M=M, z=self.redshift, mdef='200m', c=c) # physical kpc/h unit
            DS_mass_radius[iM, :] = profile.deltaSigma(rp_hikpc)

        sum_DS = np.zeros(nrp)
        for ir in range(nrp):
            sum_DS[ir] = np.trapz(mfunc_200m * selection * DS_mass_radius[:,ir], x=lnM_arr)
        DS_mean = sum_DS/nc
        a = 1/(1+self.redshift)
        DS_mean =  DS_mean * 1e6 * a**2 # convert to cMpc/h
        #DS_mean =  DS_mean * 1e-12 # convert to Mpc/h
        # plt.loglog(rp_hiMpc, DS_mean)
        # plt.savefig('test1.png')
        self.rp = rp_hiMpc
        return DS_mean


    # def solve_Mobs_th_given_Nc_cum(self, Nc_fixed):
    #     lnMobs_th_list = np.linspace(np.log(1e13), np.log(1e15), 100)
    #     Nc_list = []
    #     for lnMth in lnMobs_th_list:
    #         Nc_list.append(self.Nc_given_edges(np.exp(lnMth), 3e15)) 
    #     lnMth_interp = interp1d(Nc_list, lnMobs_th_list)
    #     lnMth_fixedNc = lnMth_interp(Nc_fixed)
    #     return np.exp(lnMth_fixedNc)

    def solve_lambda_th_given_Nc_cum(self, Nc_fixed):
        lnlam_th_list = np.linspace(np.log(1), np.log(200), 100)
        Nc_list = []
        for lnlam_th in lnlam_th_list:
            Nc_list.append(self.Nc_given_edges(np.exp(lnlam_th), 1000)) 
        lnlamth_interp = interp1d(Nc_list, lnlam_th_list)
        lnlamth_fixedNc = lnlamth_interp(Nc_fixed)
        return np.exp(lnlamth_fixedNc)

    def Nc_given_edges_list(self, lambda_bin_edges):
        #### Strategy 1 ####
        nbins = len(lambda_bin_edges) - 1
        Nc_list = []
        for ibin in range(nbins):
            lam_min = lambda_bin_edges[ibin]
            lam_max = lambda_bin_edges[ibin+1]
            Nc = self.Nc_given_edges(lam_min, lam_max)
            Nc_list.append(Nc)
        return np.array(Nc_list)


    def DS_given_edges_list(self, lambda_bin_edges):
        #### Strategy 1 ####
        nbins = len(lambda_bin_edges) - 1
        mean_DS_list = []
        for ibin in range(nbins):
            lam_min = lambda_bin_edges[ibin]
            lam_max = lambda_bin_edges[ibin+1]
            mean_DS = self.DS_given_bin(lam_min, lam_max)
            mean_DS_list.append(mean_DS)
        return np.array(mean_DS_list).flatten()

    def DS_given_counts_list(self, Nc_fixed_list): ## Nc_list_fixed from low to high richness (decreasing)
        #### Strategy 2 ####
        Nc_fixed_cum_list = np.cumsum(Nc_fixed_list[::-1]) # flip the order, high richness first
        Mth_list = []
        for Nc_fixed in Nc_fixed_cum_list:
            Mth_list.append(self.solve_lambda_th_given_Nc_cum(Nc_fixed))
        M_edges_fixed_Nc = np.append(Mth_list[::-1], 3e15) # flip the order again, low richness first
        return self.DS_given_edges_list(M_edges_fixed_Nc)


    '''
    def lnM_given_edges_list(self, Mbin_edges):
        #### Strategy 1 ####
        nbins = len(Mbin_edges) - 1
        mean_lnM_list = []
        for ibin in range(nbins):
            Mmin = Mbin_edges[ibin]
            Mmax = Mbin_edges[ibin+1]
            mean_lnM = self.lnM_given_bin(Mmin, Mmax)
            mean_lnM_list.append(mean_lnM)
        return np.array(mean_lnM_list)

    def lnM_given_counts_list(self, Nc_fixed_list): ## Nc_list_fixed from low to high richness (decreasing)
        #### Strategy 2 ####
        Nc_fixed_cum_list = np.cumsum(Nc_fixed_list[::-1]) # flip the order, high richness first
        Mth_list = []
        for Nc_fixed in Nc_fixed_cum_list:
            Mth_list.append(self.solve_Mobs_th_given_Nc_cum(Nc_fixed))
        M_edges_fixed_Nc = np.append(Mth_list[::-1], 3e15) # flip the order again, low richness first
        return self.lnM_given_edges_list(M_edges_fixed_Nc)
    '''

if __name__ == "__main__":
    sigma8_fid = 0.812
    OmegaM_fid = 0.316
    scatter_fid_arr = np.array([0, 0, 0, 0])
    mor_fid_arr = np.array([0, 0, 0, 0])

    para_fid = np.array([np.log(sigma8_fid), np.log(OmegaM_fid)]) 
    para_fid = np.append(para_fid, scatter_fid_arr)
    para_fid = np.append(para_fid, mor_fid_arr)
    
    
    c0 = ClusterDataVectorsFullLensing(para=para_fid, area=5000)

    # first, test 1 bin (threholded)
    counts = c0.Nc_given_edges(20, 1000)
    print('counts', counts)
    print('mean lensing', c0.DS_given_bin(20, 1000))
    print('solve lambda threshold = %g'%c0.solve_lambda_th_given_Nc_cum(counts))

    ## test 2 bins
    lambda_bin_edges = [20, 30, 1000] # 1 bin
    Nc_list = c0.Nc_given_edges_list(lambda_bin_edges)
    print('Strategy1 counts', Nc_list)
    DS1 = c0.DS_given_edges_list(lambda_bin_edges)
    print('Strategy1 mean lensing', DS1)

    DS2 = c0.DS_given_counts_list(Nc_list)
    print('Strategy2 mean lensing', DS2)

    # plt.loglog(c0.rp, DS1.flatten()[:11])
    # plt.loglog(c0.rp, DS2.flatten()[:11])
    # plt.savefig('test.png')
    