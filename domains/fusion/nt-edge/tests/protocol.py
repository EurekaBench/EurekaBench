"""Fixed simulator settings used to fingerprint the held-out dataset."""
CLOSURE = dict(
    w_ped=0.05,                  # pedestal width in normalised poloidal flux
    n_core_over_ped=1.6,         # the prescribed density profile, after the OFT example
    n_sep_over_ped=0.32,
    beta_p_ped_H=0.35,           # the pedestal a barrier holds: beta_p_ped_H * <Bp>^2 / 2 mu0,
                                 # <Bp> = mu0 Ip over the poloidal perimeter of the boundary
    coil_weight=0.2,             # how hard the coil currents are pulled to the reference discharge
    coil_weight_fallback=5.0,    # the pull is multiplied by this when the surfaces come out not nested
    coil_bound_factor=4.0,       # coil currents bounded at this multiple of the reference discharge's
    isoflux_weight=5.0,          # weight of every boundary point and of the X-point in the fit
    chi_L=1.0,                   # m^2/s, the diffusivity of the barrier-free edge
    psi_pedestal=0.8,            # the pedestal region GPEC is read over
    access_beta_p=0.12,          # the pedestal the unstable band is read on, below the first
    psi_band=0.95,               # the steep part of the pedestal the unstable band is read over
    band_max=7.5,                # the barrier is entered where the second boundary sits below
    barrier_ladder=(0.85, 0.7),  # fractions of the barrier pedestal tried when the equilibrium
                                 # does not hold the full one
    f_outer=0.6,                 # share of P_SOL reaching the outer target
    lambda_eich=(0.63, -1.19),   # lambda_q [mm] = 0.63 Bp_mid^-1.19, Eich 2013 regression 14
    c_imp=(1.0, 2.0),            # tau_imp/tau_E = c0 + c1 barrier max(p_ped/p_ped_L - 1, 0)
    psi_lcfs=0.995,              # the closed surface metrics are read on
    psi_sol=1.005,               # the open surface the divertor geometry is read on
    beta_N_seed=1.5,             # the pressure of the first equilibrium of a setting
    P_SOL_guess=0.7,             # P_SOL / P_heat before the first TORAX run
    Z_imp=6.0,                   # carbon
    A_i=2.0,                     # deuterium
)

TORAX = dict(n_rho=25, t_final=0.5, t_final_first=0.3, max_dt=0.05, transport="qlknn", n_surfaces=100,
             last_surface_factor=0.99, cocos=7, chi_min=0.05, chi_max=10.0, D_e_min=0.05)
