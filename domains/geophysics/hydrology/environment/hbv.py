import torch


class HBV:
    PARAM_RANGES = {
        "FC": (50.0, 1000.0),
        "BETA": (0.0, 6.0),
        "LP": (0.2, 1.0),
        "BETAET": (0.3, 5.0),
        "TT": (-2.5, 2.5),
        "CFMAX": (0.5, 10.0),
        "K0": (0.05, 0.999),
        "K1": (0.01, 0.9),
        "K2": (0.001, 0.2),
        "UZL": (0.0, 100.0),
        "PERC": (0.0, 10.0),
        "CFR": (0.0, 0.1),
        "CWH": (0.0, 0.2),
        "ALPHA_GAM": (0.1, 3.0),
        "BETA_GAM": (0.1, 3.0),
    }
    PARAM_NAMES = list(PARAM_RANGES)
    PARAM_UNITS = {"FC": "mm", "BETA": "-", "LP": "-", "BETAET": "-", "TT": "degC",
                   "CFMAX": "mm/degC/day", "K0": "1/day", "K1": "1/day", "K2": "1/day",
                   "UZL": "mm", "PERC": "mm/day", "CFR": "-", "CWH": "-",
                   "ALPHA_GAM": "-", "BETA_GAM": "day"}
    POSITIVE = ("FC", "LP", "CFMAX", "ALPHA_GAM", "BETA_GAM")

    STORAGES = ("SNOWPACK", "MELTWATER", "SM", "SUZ", "SLZ")
    FLUXES = ("MELT", "REFREEZING", "TOSOIL", "RECHARGE", "EXCESS", "ETACT",
              "PERCOLATION", "Q0", "Q1", "Q2")
    INITIAL_STATES = {"SNOWPACK": 0.001, "MELTWATER": 0.001, "SM": 0.001, "SUZ": 0.001,
                      "SLZ": 0.001}
    SM_FLOOR = 1e-5
    UH_LEN = 15

    def __init__(self, uh_len=None):
        self.uh_len = int(uh_len) if uh_len else self.UH_LEN

    def initial_state(self, n_series, dtype, device, initial_states=None):
        begin = dict(self.INITIAL_STATES)
        if initial_states:
            begin.update({k: float(v) for k, v in initial_states.items()})
        return {k: torch.full((n_series,), begin[k], dtype=dtype, device=device)
                for k in self.STORAGES}

    def snow(self, prcp, tmean, state, p, zero):
        # precipitation below the threshold accumulates, and what melts is held by the
        # pack until it passes the water that pack can carry
        is_snow = tmean < p["TT"]
        snow = torch.where(is_snow, prcp, zero)
        rain = torch.where(is_snow, zero, prcp)
        sp = state["SNOWPACK"] + snow
        melt = torch.minimum(torch.clamp(p["CFMAX"] * (tmean - p["TT"]), min=0.0), sp)
        mw = state["MELTWATER"] + melt
        sp = sp - melt
        refr = torch.minimum(
            torch.clamp(p["CFR"] * p["CFMAX"] * (p["TT"] - tmean), min=0.0), mw)
        sp = sp + refr
        mw = mw - refr
        tosoil = torch.clamp(mw - p["CWH"] * sp, min=0.0)
        state["SNOWPACK"] = sp
        state["MELTWATER"] = mw - tosoil
        return rain + tosoil, {"MELT": melt, "REFREEZING": refr, "TOSOIL": tosoil}

    def soil(self, inflow, pet, state, p):
        # the wetter the soil the larger the share of the input that runs off, and what
        # stays evaporates at a rate the soil moisture itself sets
        sm = state["SM"]
        wetness = torch.clamp((sm / p["FC"]) ** p["BETA"], min=0.0, max=1.0)
        recharge = inflow * wetness
        sm = sm + inflow - recharge
        excess = torch.clamp(sm - p["FC"], min=0.0)
        sm = sm - excess
        evapfactor = torch.clamp((sm / (p["LP"] * p["FC"])) ** p["BETAET"],
                                 min=0.0, max=1.0)
        etact = torch.minimum(pet * evapfactor, sm)
        state["SM"] = torch.clamp(sm - etact, min=self.SM_FLOOR)
        return recharge, excess, {"RECHARGE": recharge, "EXCESS": excess,
                                  "ETACT": etact}

    def response(self, recharge, excess, state, p):
        # percolation first, then the outlet that acts only above its threshold, then the
        # two linear reservoirs
        suz = state["SUZ"] + recharge + excess
        percolation = torch.minimum(suz, p["PERC"])
        suz = suz - percolation
        q0 = p["K0"] * torch.clamp(suz - p["UZL"], min=0.0)
        suz = suz - q0
        q1 = p["K1"] * suz
        state["SUZ"] = suz - q1
        slz = state["SLZ"] + percolation
        q2 = p["K2"] * slz
        state["SLZ"] = slz - q2
        return q0 + q1 + q2, {"PERCOLATION": percolation, "Q0": q0, "Q1": q1, "Q2": q2}

    def routing(self, q, p):
        # a gamma unit hydrograph read at the middle of each day and rescaled to sum to
        # one, convolved with the outflow the storages produced
        t = torch.arange(0.5, self.uh_len, 1.0, dtype=q.dtype, device=q.device)[None, :]
        a = p["ALPHA_GAM"][:, None]
        b = p["BETA_GAM"][:, None]
        w = torch.exp((a - 1.0) * torch.log(t) - t / b - torch.lgamma(a)
                      - a * torch.log(b))
        w = w / w.sum(dim=1, keepdim=True)
        y = torch.zeros_like(q)
        n = q.shape[1]
        for k in range(min(w.shape[1], n)):
            y[:, k:] += w[:, k:k + 1] * q[:, :n - k]
        return y

    def simulate(self, prcp, pet, tmean, par, initial_states=None,
                 collect_states=False):
        dtype = prcp.dtype
        device = prcp.device
        n_series, n_days = prcp.shape
        p = {k: par[k].to(dtype) for k in par}
        zero = torch.zeros((), dtype=dtype, device=device)
        state = self.initial_state(n_series, dtype, device, initial_states)

        qsim = torch.zeros((n_series, n_days), dtype=dtype, device=device)
        states = None
        if collect_states:
            states = {k: torch.zeros((n_series, n_days), dtype=dtype, device=device)
                      for k in self.STORAGES + self.FLUXES}

        for j in range(n_days):
            inflow, snow_flux = self.snow(prcp[:, j], tmean[:, j], state, p, zero)
            recharge, excess, soil_flux = self.soil(inflow, pet[:, j], state, p)
            qsim[:, j], response_flux = self.response(recharge, excess, state, p)
            if collect_states:
                for name, value in state.items():
                    states[name][:, j] = value
                for flux in (snow_flux, soil_flux, response_flux):
                    for name, value in flux.items():
                        states[name][:, j] = value

        out = {"streamflow": self.routing(qsim, p), "final": dict(state)}
        if collect_states:
            out["states"] = states
        return out
