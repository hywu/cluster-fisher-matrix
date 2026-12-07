#!/usr/bin/env python
import numpy as np
import matplotlib.pyplot as plt

from cluster_data_vectors_full_lensing import ClusterDataVectorsFullLensing

#cov_name = '5k30_z0.3'
#area = 5000

def fisher_counts(lambda_bin_edges, n_knots, area, n_src):#, scatter_prior=100, lnMbias_prior=100):
    lnsigma8_fid = np.log(0.812)
    lnOmegaM_fid = np.log(0.316)
    scatter_knots_fid = np.zeros(n_knots)
    mor_knots_fid = np.zeros(n_knots)

    para_fid = np.array([lnsigma8_fid, lnOmegaM_fid]) 
    para_fid = np.append(para_fid, scatter_knots_fid)
    para_fid = np.append(para_fid, mor_knots_fid)

    npara = len(para_fid)

    c1 = ClusterDataVectorsFullLensing(para=para_fid, area=area)
    Nc_fid_list = c1.Nc_given_edges_list(lambda_bin_edges)
    DS_fid_list = c1.DS_given_edges_list(lambda_bin_edges)
    #print('Nc_fid_list', Nc_fid_list)

    cov_counts = np.diag(Nc_fid_list) # TODO!
    cov_counts_inv = np.linalg.inv(cov_counts)


    from shape_noise import shape_noise  # TODO!
    var_lensing = []
    for N_lens in Nc_fid_list:
        result = shape_noise(
            N_lens=N_lens,
            n_src=n_src,                             # arcmin^-2
            sigma_gamma=0.26,                       # per-component RMS
            rp_edges=np.geomspace(0.03, 30, 16)[-12:],  # comoving Mpc/h # TODO
            Omega_m=0.3, # TODO
            h=0.7, #TODO
            zlens=0.3,
            zsource=1.0,
            comoving=True,
        )
        var_lensing.extend(result["var_DeltaSigma"])

    cov_lensing = np.diag(var_lensing)
    print('np.shape(cov_lensing)', np.shape(cov_lensing))
    cov_lensing_inv = np.linalg.inv(cov_lensing)    
    #cov_counts = np.loadtxt(f'cov/cov_counts_{cov_name}.dat')
    #cov_lensing = np.loadtxt(f'cov/cov_lensing_{cov_name}.dat')


    fisher_matrix_1_counts = np.zeros((npara, npara)) # strategy 1
    fisher_matrix_1_lensing = np.zeros((npara, npara)) # strategy 1
    fisher_matrix_2 = np.zeros((npara, npara)) # strategy 2

    #plt.figure(figsize=(18,18))    

    for ipara in range(npara):

        shift1 = np.zeros([npara]) 
        delta_para = 0.01 * para_fid[ipara]
        delta_para = max(0.01, delta_para) # avoid delta_para = 0
        shift1[ipara] = shift1[ipara] + delta_para

        c_p = ClusterDataVectorsFullLensing(para=para_fid+shift1, area=area)
        c_m = ClusterDataVectorsFullLensing(para=para_fid-shift1, area=area)

        dNdpi = c_p.Nc_given_edges_list(lambda_bin_edges) - c_m.Nc_given_edges_list(lambda_bin_edges)
        dNdpi = dNdpi / (2 * delta_para)
        #print(ipara, 'dNdpi', dNdpi)
                
        dL1_dpi = c_p.DS_given_edges_list(lambda_bin_edges) - c_m.DS_given_edges_list(lambda_bin_edges)
        dL1_dpi = dL1_dpi / (2 * delta_para)
        #print(ipara, 'dL1_dpi', dL1_dpi)

        #### strategy 2 ###
        dL2_dpi = c_p.DS_given_counts_list(Nc_fid_list) - c_m.DS_given_counts_list(Nc_fid_list)
        dL2_dpi = dL2_dpi / (2 * delta_para)
        #print(ipara, 'dL2_dpi', dL2_dpi)

        # plt.subplot(3,3,ipara+1)
        # line = plt.plot(dL1_dpi/DS_fid_list)
        # plt.plot(dL2_dpi/DS_fid_list, ls='--', c=line[0].get_c())
                
        for jpara in range(ipara, npara):

            if jpara == ipara:
                dNdpj = dNdpi * 1.
                dL1_dpj = dL1_dpi * 1.
                dL2_dpj = dL2_dpi * 1.
            else:
                shift2 = np.zeros([npara]) 
                delta_para = 0.01 * para_fid[jpara]
                delta_para = max(0.01, delta_para) # avoid delta_para = 0

                shift2[jpara] = shift2[jpara] + delta_para
                c_p = ClusterDataVectorsFullLensing(para=para_fid+shift2, area=area)
                c_m = ClusterDataVectorsFullLensing(para=para_fid-shift2, area=area)

                dNdpj = c_p.Nc_given_edges_list(lambda_bin_edges) - c_m.Nc_given_edges_list(lambda_bin_edges)
                dNdpj = dNdpj / (2 * delta_para) 
                
                dL1_dpj = c_p.DS_given_edges_list(lambda_bin_edges) - c_m.DS_given_edges_list(lambda_bin_edges)
                dL1_dpj = dL1_dpj / (2 * delta_para)
    
                #### strategy 2 ###
                dL2_dpj = c_p.DS_given_counts_list(Nc_fid_list) - c_m.DS_given_counts_list(Nc_fid_list)
                dL2_dpj = dL2_dpj / (2 * delta_para)
                
            fisher_matrix_1_counts[ipara, jpara] = dNdpi.T @ cov_counts @ dNdpj   
            print('len(dL1_dpj)', len(dL1_dpj))
            print('len(cov_lensing_inv)', len(cov_lensing_inv))
            
            fisher_matrix_1_lensing[ipara, jpara] = dL1_dpi.T @ cov_lensing_inv @ dL1_dpj

            fisher_matrix_2[ipara, jpara] = dL2_dpi.T @ cov_lensing_inv @ dL2_dpj   
            
            if ipara != jpara:
                fisher_matrix_1_counts[jpara, ipara] = fisher_matrix_1_counts[ipara, jpara] * 1.
                fisher_matrix_1_lensing[jpara, ipara] = fisher_matrix_1_lensing[ipara, jpara] * 1.
                fisher_matrix_2[jpara, ipara] = fisher_matrix_2[ipara, jpara] * 1.

    #np.savez(f"fisher/fisher_counts_{n_knots}knots.npz", fisher_matrix_1_counts=fisher_matrix_1_counts)
   
    np.savez(f"fisher/fisher_{n_knots}knots_{area}_{n_src}.npz", fisher_matrix_1_counts=fisher_matrix_1_counts, fisher_matrix_1_lensing=fisher_matrix_1_lensing, fisher_matrix_2=fisher_matrix_2)

    #fisher_matrix_1[0,0]/fisher_matrix_2[0,0] # 
    # print('fisher 1', fisher_matrix_1)#, cov_1)
    # print('fisher 2', fisher_matrix_2)#, cov_2)
    
    #### add prior to nuisance parameters
    #fisher_matrix_1[2,2] += scatter_prior**-2
    #fisher_matrix_2[2,2] += scatter_prior**-2

    #fisher_matrix_1[3,3] += lnMbias_prior**-2
    #fisher_matrix_2[3,3] += lnMbias_prior**-2


if __name__ == "__main__":
    #lambda_bin_edges = [5e13, 1e14, 2e14, 4e14, 8e14, 5e15]
    lambda_bin_edges = np.geomspace(20, 200, 4)


    #fisher_counts(lambda_bin_edges, n_knots=3, area=5000, n_src=10)
    fisher_counts(lambda_bin_edges, n_knots=3, area=5000, n_src=10)
    fisher_counts(lambda_bin_edges, n_knots=4, area=5000, n_src=10)
    fisher_counts(lambda_bin_edges, n_knots=5, area=5000, n_src=10)

    #plt.savefig('test.png')
    # print('Ratio 2', fisher_FoM_ratio(10, 0.05, lambda_bin_edges, scatter_prior=1e-6, lnMbias_prior=1e-6))
    # print('Ratio 3', fisher_FoM_ratio(10, 0.01, lambda_bin_edges))
    # print('Ratio 4', fisher_FoM_ratio(100, 0.005, lambda_bin_edges))

