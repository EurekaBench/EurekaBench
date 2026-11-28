# HBV: a conceptual rainfall–runoff model

HBV is a lumped conceptual rainfall–runoff model. For one catchment it takes daily
precipitation, mean air temperature and potential evapotranspiration, carries that water
through a snow store, a soil store and two groundwater stores, and produces the catchment's
daily streamflow. How much water moves along each path is fixed by 15 parameters, given per
run.

Everything the model can do is reached through three commands: `list_catchments` and
`get_forcing` (the meteorological record the model is driven with) and `run` (integrate the
model).

## Usage

The CLI script is at `/workspace/bb_cli.py`:

```bash
python /workspace/bb_cli.py <command> [--arg value ...]
```

List and dict arguments are passed as JSON strings, e.g.
`--catchment '["01013500","01022500"]'`,
`--parameters '[[500,2,0.6,1.5,0,4,0.3,0.1,0.05,20,2,0.05,0.1,1.5,1.5]]'`,
`--initial_states '{"SM": 100.0}'`. The files the commands write go to
`/workspace/observations/`. `list_catchments`, `get_forcing` and `run` are the only
commands.

## 1. The catchments and their forcing

The model is driven with a daily record of gauged catchments of the contiguous United
States, on a calendar with no gaps.

- `list_catchments` writes the catchment identifiers with the two-digit hydrologic region
  each sits in, and the first and last day of the record.
- `get_forcing --catchment <id> [--start YYYY-MM-DD] [--end YYYY-MM-DD]` writes the three
  forcing series of one catchment, or of a JSON list of catchments, over the requested span:
  `prcp` (precipitation, mm/day), `tmean` (mean air temperature, °C) and `pet` (potential
  evapotranspiration, mm/day), with the matching `date` strings. `start` and `end` are
  inclusive and default to the whole record.

## 2. The 15 parameters

`--parameters` takes them either as a JSON object keyed by name or as a JSON list in exactly
this order.

| # | Parameter | Range | Unit | Meaning |
|---|-----------|-------|------|---------|
| 1 | `FC` | [50, 1000] | mm | maximum soil moisture storage |
| 2 | `BETA` | [0, 6] | – | shape coefficient governing the fate of water input to the soil |
| 3 | `LP` | [0.2, 1] | – | threshold for the reduction of evapotranspiration |
| 4 | `BETAET` | [0.3, 5] | – | shape parameter for actual evapotranspiration |
| 5 | `TT` | [-2.5, 2.5] | °C | threshold temperature for snow/rain partitioning and melt |
| 6 | `CFMAX` | [0.5, 10] | mm/°C/day | degree-day factor for snowmelt |
| 7 | `K0` | [0.05, 0.999] | 1/day | recession constant of the surface outlet |
| 8 | `K1` | [0.01, 0.9] | 1/day | recession constant of the upper storage |
| 9 | `K2` | [0.001, 0.2] | 1/day | recession constant of the lower storage |
| 10 | `UZL` | [0, 100] | mm | threshold of the surface outlet in the upper storage |
| 11 | `PERC` | [0, 10] | mm/day | maximum percolation from the upper to the lower storage |
| 12 | `CFR` | [0, 0.1] | – | refreezing coefficient of liquid water within the snowpack |
| 13 | `CWH` | [0, 0.2] | – | liquid water holding capacity of the snowpack |
| 14 | `ALPHA_GAM` | [0.1, 3] | – | shape parameter of the routing |
| 15 | `BETA_GAM` | [0.1, 3] | day | scale parameter of the routing |

The ranges are the ranges over which the parameters are defined. `FC`, `LP`, `CFMAX`,
`ALPHA_GAM` and `BETA_GAM` have to be greater than zero; any finite values are otherwise
accepted.

## 3. Running the model: `run`

| Argument | Default | Meaning |
|----------|---------|---------|
| `--parameters` | required | one parameter set, or a JSON list of parameter sets, each a list of the 15 values in the order of section 2 or an object keyed by name |
| `--catchment` | required | one catchment identifier, applied to every parameter set, or a JSON list with one identifier per parameter set |
| `--start` | first day of the record | first day of the run, `YYYY-MM-DD`, inclusive |
| `--end` | last day of the record | last day of the run, `YYYY-MM-DD`, inclusive |
| `--initial_states` | every storage at 0.001 mm | JSON object setting any of `SNOWPACK`, `MELTWATER`, `SM`, `SUZ`, `SLZ`, in mm |
| `--save_states` | `False` | also write the internal storages and fluxes, day by day |
| `--output_name` | `"run1"` | name of the output file (letters, digits, `.`, `_`, `-`) |

Each parameter set is integrated independently over the same days, so one call can carry a
single set or many. Up to 200000 parameter sets and 20000 days are accepted per call. Every
storage starts a run at 0.001 mm unless `--initial_states` says otherwise, and the run keeps
no history of anything before its first day.

## 4. What `run` writes

An `.npz` under `/workspace/observations/`, loadable with `numpy.load`, holding:

- `streamflow`: `(n_parameter_sets, n_days)`, mm/day — the catchment's outflow as a depth
  over the catchment, on the same daily grid as the forcing.
- `date`: `(n_days,)` strings, `parameter_order`: the 15 names, `parameters`:
  `(n_parameter_sets, 15)` as given, `catchment`: `(n_parameter_sets,)`.
- `final_SNOWPACK`, `final_MELTWATER`, `final_SM`, `final_SUZ`, `final_SLZ`: each storage on
  the last day of the run.
- with `--save_states True`, one `(n_parameter_sets, n_days)` array per internal variable:
  the storages `SNOWPACK`, `MELTWATER`, `SM`, `SUZ`, `SLZ` (mm) and the fluxes `MELT`,
  `REFREEZING`, `TOSOIL`, `RECHARGE`, `EXCESS`, `ETACT`, `PERCOLATION`, `Q0`, `Q1`, `Q2`
  (mm/day).

The command returns the path of the file, the array shapes, the units, the span of days and
how long the integration took.

## 5. Cost

The model is integrated one day at a time over the requested span, with every parameter set
advanced together, so the time a call takes is set mainly by the number of days and grows
only weakly with the number of parameter sets: a few thousand sets over a few thousand days
return in seconds. `--save_states True` writes 15 arrays instead of one, so a long run over
many parameter sets can reach several gigabytes; `--start` and `--end` keep that in hand.
Reusing the same `--output_name` overwrites the earlier file.


The simulator is a host-side service. Its weather archive is private and checked at startup; you obtain allowed forcing records through `get_forcing`. Catchments withheld for generalisation are absent from `list_catchments` and cannot be queried. No observed streamflow or hidden parameter answers are included in that weather archive.

`output_name` must start with a letter or digit, contain only letters, digits, `.`, `_`, `-`, and be at most80 characters. Outputs are published atomically. Requests whose estimated working arrays exceed4GiB are rejected before allocation; split the parameter batch or shorten the date span. Ordinary invalid requests do not terminate the service. The model module `/workspace/hbv.py` is provided for your numerical recovery algorithm; the trusted scorer uses its own unchanged copy.

The supplied HBV includes a boundary guard for records shorter than its15-day routing kernel. It truncates the convolution to available days while keeping the full original15-day weights; longer simulations and all held-out windows retain the original calculation.
