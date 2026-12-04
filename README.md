# Property prices map

Interactive marimo notebook that puts England & Wales homes on a map: every house sale (HM Land
Registry Price Paid Data) plus every home in the Energy Performance Certificate (EPC) register,
including rented homes that rarely sell, with tenure (owner-occupied / private rent / social rent),
property type, age, floor area and rooms from the EPCs. Locations are exact (building-level) where the sale address can be
matched to an Energy Performance Certificate (EPC) -> UPRN -> OS Open UPRN coordinate, and
postcode-level (OS Code-Point Open) otherwise.

Prices come from every sale since 2008, adjusted to today with the UK House Price Index. §1b fills in
a value for homes that haven't sold (same-postcode sales, then the nearest sales in postcodes with a
similar share of social housing) and maps actual and estimated prices together, with a check of how
accurate the estimates are.

§2 adds the homes up over the 350 m hex grid used across Safer Streets (the same grid and hex IDs as
`osm_land_use`). §2a estimates each hex's tenure mix (social rent / private rent / owner-occupied and other)
two ways: from the EPC register, filling the homes it misses from Census 2021 by output area
(*Census-calibrated*), and from the Census's own mix by output area plus new builds since, placed within the
output area by the register (*Census-anchored*). Both are saved in `data/processed/hex_tenure_v2.parquet`.
§2b gives each hex a typical house price and £/m²: every home in the EPC register is valued nationally with
§1b's rules, homes missing from the register are allowed for by tenure using §2a, and prices can be shown as a
multiple of the hex's police force area, local authority or surroundings. It also measures how mixed each hex's
prices are and how sharply it steps to its neighbours (a first go at edges between cheap and dear housing).
Saved in `data/processed/hex_prices_v1.parquet`.

## Quick start

```bash
uv sync                                   # create the environment
uv run marimo edit land_registry_notebook.py    # open the notebook (runs automatically)
```

The first run downloads and builds several things (see below) and takes a while, mostly
download time. After that it is fast.

## One-off setup: EPC API token

The EPC register is published as one huge bulk file. The notebook fetches it through the
register's API, keeps only the columns it needs, and deletes the rest. For that it needs a
token:

1. Sign in (free GOV.UK One Login) at <https://get-energy-performance-data.communities.gov.uk/>
   and copy the **bearer token** from your *my account* page.
2. Create a file called `.env` in the project folder (next to `land_registry_notebook.py`) containing
   one line:

   ```
   EPC_API_TOKEN=paste-your-token-here
   ```

`.env` is git-ignored. Use your own token (don't share one between people) and never commit it
or paste it into chat. The token is only used for the one-off EPC build.

## What gets downloaded (all in `data/`, not committed)

| Folder | What | Size | How it gets there |
|---|---|---|---|
| `raw/price_paid/` | HMLR yearly sales CSVs | ~160 MB / year | notebook downloads |
| `raw/code_point_open/` | OS postcode centres | ~15 MB | notebook downloads |
| `raw/os_open_uprn/` | OS UPRN coordinates (zip) | ~620 MB | notebook downloads |
| `raw/uk_hpi/` | UK House Price Index full file (latest monthly release) | ~35 MB | notebook downloads; refreshed when a new release is out |
| `processed/sales_by_uprn.parquet` | Every sale since 2007 matched to its UPRN (first, latest and latest category A sale, history), used to infer tenure for new builds and for §2b's prices | ~140 MB | built from the Price Paid files (about 2 minutes); rebuilt monthly |
| `processed/os_open_uprn.parquet` | UPRN -> coordinates | ~240 MB | built once from the zip |
| `processed/epc_lookup.parquet` | Every EPC certificate's postcode, address lines, UPRN, date, floor area, tenure, reason, property type, built form, age band, floor level and rooms | ~330 MB | built once from the EPC bulk file |
| `raw/census/` | Census 2021 tenure of household (TS054), all geographies | ~4 MB | notebook downloads (§2a) |
| `raw/oa_boundaries/` | Output area (2021) boundaries, generalised, with LSOA names | ~45 MB | notebook downloads from the ONS feature service (§2a, about 1½ minutes) |
| `processed/uprn_oa_hex.parquet` | Every UPRN in England & Wales -> output area and 350 m hex | ~100 MB | built once (about 1½ minutes); rebuilt when OS Open UPRN changes |
| `processed/hex_tenure_v2.parquet` | §2a's output: tenure mix per hex (Census-calibrated, Census-anchored and EPC register only), keyed by `hex_id` | ~30 MB | built in under a minute; rebuilt when its inputs change |
| `processed/la_tenure_v2.parquet` | §2a's check against the Census, by local authority | small | built with the above |
| `raw/pfa_boundaries/` | Police force area (Dec 2023) boundaries, generalised | ~5 MB | notebook downloads from the ONS (§2b) |
| `processed/home_values_v1.parquet` | Every home in the EPC register with a value at today's prices (its sale, or §1b's estimate run nationally) | ~400 MB | built in a few minutes (about 10 GB of memory); rebuilt when its inputs change |
| `processed/hex_prices_v1.parquet` | §2b's output: typical price, £/m², comparisons and spreads per hex, keyed by `hex_id` | ~150 MB | built in about a minute |

**EPC build:** the API's bulk file is an 8 GB zip (~98 GB unpacked), but most of it is
"recommendations" data we don't use. The notebook reads the zip remotely and downloads only the
`certificates` files (~5 GB), one year at a time, condenses each to a few columns, and deletes
the temporary files. The zip is never stored. While it runs, the only files on disk are in
`data/tmp/epc_build/` (at most one year's CSV, <= 2 GB, plus small finished yearly files); that
folder is deleted when the build finishes. If the build is interrupted, re-running the notebook
resumes from the last finished year. It takes a few minutes and is never repeated.

To keep more EPC columns (energy rating, heating costs, ...) edit `condense_csv` and
`EPC_COLUMNS` in the notebook (Reference section, "EPC lookup") and bump `EPC_LOOKUP_VERSION`; a
lookup missing a column is rebuilt automatically on the next run.

Without a token (and without an existing lookup) the notebook still works, using postcode-level
locations only.

## Notes

* EPC address data has licence restrictions (energy-efficiency purposes / non-commercial
  research); see "Limitations and licences" at the end of the notebook. Keep outputs internal unless you've checked. The
  UPRN and floor-area columns are open data.
* The notebook loads every sale since 2008 (about 17 million). Selecting `(ALL ENGLAND & WALES)` runs
  the address matching over all of them: three years took about 45 s and ~9 GB of memory, so the full window
  needs several times that. Work one local authority at a time. §1b (filling in prices for unsold homes) only
  runs for a single local authority.
