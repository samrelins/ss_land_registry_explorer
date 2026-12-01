# Hex-level housing features from Land Registry and EPC data

Nov 30, 2026 · @Sam Relins

## Purpose

Each residential 350 m hex gets a short housing profile built from HM Land Registry sale prices and the Energy Performance Certificate (EPC) register. Both are recorded per address and updated monthly, so the profile is finer-grained and more current than Census 2021 and can sit alongside census features.

The profile answers three questions:

1. **What is housing here worth?** Median sale price per m², adjusted to today's prices.
2. **How much of the housing does that price describe?** Prices only come from homes that are bought and sold. Hexes made up mostly of social or private rented homes have few sales, so their price says little about who lives there. The profile records tenure mix and sales coverage so every price is read alongside how representative it is.
3. **How sharply does value change across the area?** Spread and contrast measures pick up boundaries between cheaper and more expensive housing, which the criminology literature links to crime.

One presentation rule follows from the second question: £/m² is never shown without its number of sales, its sales-coverage flag and the hex's tenure shares beside it.

## Data sources

Four open datasets, joined on the property's UPRN (its permanent ID).

| Source | What it gives | Notes |
| --- | --- | --- |
| [HMLR Price Paid Data](https://www.gov.uk/guidance/about-the-price-paid-data) | Every residential sale in England and Wales: price, date, address, property type, new build, freehold/leasehold | Use category A (standard market sales) only. Discounted Right to Buy sales are not included. |
| [EPC register](https://get-energy-performance-data.communities.gov.uk/) | One certificate per assessment: address, UPRN, floor area, tenure at the time, why the certificate was made (sale, let, new build), property type | A home gets an EPC when it is built, sold or let. |
| [OS Open UPRN](https://www.ordnancesurvey.co.uk/products/os-open-uprn) | Coordinates for every UPRN | Places each home in a hex. |
| [UK House Price Index](https://landregistry.data.gov.uk/app/ukhpi/) | Monthly price index by local authority, back to 1995 | Adjusts older sale prices to today. |

Sales are linked to EPCs by matching addresses within the same postcode. Nationally, about 96% of properties sold in 2023–25 matched (flats about 90%).

The EPC register covers [just over 71% of dwellings in England](https://www.ons.gov.uk/peoplepopulationandcommunity/housing/articles/energyefficiencyofhousinginenglandandwales/2025): 94% of homes built since 2012 but 61% of those built before 1930. The missing homes are mostly owner-occupied homes that have not changed hands since 2008. Rented homes are well covered because every new let needs a certificate.

## Definitions

Every feature below is calculated from these sets and terms.

- **Reference month:** the latest complete month in the Price Paid data. All prices are adjusted to this month.
- **Hex:** a 350 m hexagon (measured flat side to flat side) on the lattice used in the `osm_land_use` notebook. A home is assigned to the hex whose centre is nearest its OS Open UPRN coordinate.
- **Neighbourhood of a hex, N(h):** hex h plus its six adjacent hexes, about 1 km across.
- **Stock set D:** every UPRN with at least one domestic EPC. Each takes the values on its most recent certificate: floor area in m² (kept only if 15–1,000), tenure (owner-occupied, rented private, rented social, or unknown) and property type (house, bungalow, flat, maisonette, park home).
- **Sales set S:** Price Paid records that are category A, property type D/S/T/F, not deleted, with exact duplicate rows removed, dated within the five years up to the reference month, and matched to a UPRN in D that has a valid floor area. One record per UPRN: its most recent sale in those five years.
- **Residential hex:** a hex with at least 50 homes from D. Features are reported only for residential hexes.
- **Adjusted price** of a sale, where HPI is the UK House Price Index for the sale's local authority and property type (the all-property series where no type series exists):

```latex
\text{adjusted price} = \text{price} \times \frac{\text{HPI}(\text{LA}, \text{type}, \text{reference month})}{\text{HPI}(\text{LA}, \text{type}, \text{sale month})}
```

- **Price per m² of a sale:** adjusted price divided by the home's EPC floor area.

## Features per hex

The output is one row per residential hex with the 23 columns below. "In h" means members of the set assigned to hex h; "in N(h)" means assigned to h or any of its six neighbours.

### Value

| Column | Calculation | Unit |
| --- | --- | --- |
| `n_sales` | Number of sales in S in h. | count |
| `price_m2_hex` | Median of price per m² over sales in S in h. | £/m² |
| `n_sales_nbhd` | Number of sales in S in N(h). | count |
| `price_m2_nbhd` | Median of price per m² over sales in S in N(h). | £/m² |
| `price_m2` | `price_m2_hex` if `n_sales` is 10 or more, otherwise `price_m2_nbhd`. This is the headline value. | £/m² |
| `price_m2_source` | Which of the two was used: `hex` or `nbhd`. | text |

### Tenure

| Column | Calculation | Unit |
| --- | --- | --- |
| `n_homes` | Number of homes in D in h. | count |
| `pct_tenure_known` | Homes in D in h whose tenure is not unknown, divided by `n_homes`. | % |
| `pct_owner_occ` | Homes in D in h recorded as owner-occupied, divided by homes in D in h with known tenure. | % |
| `pct_private_rent` | Same, for rented (private). | % |
| `pct_social_rent` | Same, for rented (social). | % |
| `pct_never_sold` | Homes in D in h with no Price Paid record of any category, from 2007 to the reference month, matched to their UPRN, divided by `n_homes`. | % |

An EPC is made when a home is built, sold or let. A home in D that has not been sold since 2007 therefore most likely got its certificate when it was let or built, so `pct_never_sold` is a check on the two rented shares that does not depend on the tenure field.

Owner-occupied homes that have not changed hands since 2008 are often missing from D. The tenure shares therefore overstate renting, and should be used to compare hexes rather than read as true percentages.

### Housing stock

| Column | Calculation | Unit |
| --- | --- | --- |
| `median_floor_area` | Median floor area over homes in D in h. | m² |
| `pct_flats` | Homes in D in h with property type flat or maisonette, divided by `n_homes`. | % |
| `pct_new_build` | Sales in S in h flagged as new build in the Price Paid data, divided by `n_sales`. | % |
| `owner_turnover` | (`n_sales` ÷ 5) ÷ (`n_homes` × `pct_owner_occ`). Sales include cash buy-to-let purchases. | sales per owner-occupied home per year |

### Reliability flags

| Column | Calculation | Unit |
| --- | --- | --- |
| `sales_coverage` | `n_sales` ÷ `n_homes`: the share of homes in the hex that sold in the five years. | % |
| `flag_low_coverage` | `very low` if `sales_coverage` is under 3%, `low` if under 5%, otherwise blank. | text |
| `size_ratio` | Median floor area over sales in S in h, divided by `median_floor_area`. Calculated only when `n_sales` is 10 or more. | ratio |
| `flag_size_mismatch` | True if `size_ratio` is above 1.25 or below 0.8. | true/false |

`flag_low_coverage` marks hexes where most homes are not represented in the price, usually because most are rented. `flag_size_mismatch` marks hexes where the homes that sold are a different size from the housing as a whole, so the price describes only part of it.

### Disparity

| Column | Calculation | Unit |
| --- | --- | --- |
| `price_spread` | 75th percentile minus 25th percentile of ln(price per m²) over sales in S in N(h). Calculated only when `n_sales_nbhd` is 30 or more. | log points |
| `price_contrast` | Largest value, over the six neighbours g, of \|ln(`price_m2_hex` of h) − ln(`price_m2_hex` of g)\|. Uses only neighbours with `n_sales` of 10 or more; blank if h itself has fewer than 10. | log points |
| `tenure_contrast` | Largest value, over the residential neighbours g, of \|`pct_social_rent` of h − `pct_social_rent` of g\|. | percentage points |

Log points convert to ratios by exponentiating: a `price_spread` of 0.5 means the upper-quartile sale is about 1.65 times the lower-quartile sale per m², and a `price_contrast` of 0.69 means one hex is twice the price per m² of its neighbour.

The neighbourhood N(h) is used because a boundary between cheap and expensive housing can run through a hex or along its edge, and N(h) contains both cases. This follows the overlapping-neighbourhood approach of [Hipp & Boessen (2013)](https://escholarship.org/content/qt71m5522z/qt71m5522z_noSplash_992869bf9a1ed4089d42b7768d880bf1.pdf), who found inequality measured this way had much stronger links to crime than in fixed areas.

High `price_spread` with low `price_contrast` means homes of different values are mixed together. High values of both mean a boundary between distinct areas, studied as neighbourhood boundaries by [Legewie (2018)](https://ideas.repec.org/a/spr/demogr/v55y2018i5d10.1007_s13524-018-0708-1.html) and as social frontiers by [Dean et al. (2016)](https://eprints.whiterose.ac.uk/127621/20/Dean_et_al-2016-Tijdschrift_voor_economische_en_sociale_geografie.pdf). `tenure_contrast` picks up estate boundaries that the price measures miss, because the estate side has few or no sales.

## Reading the features together

Each hex gets one housing label from the rules below, stored as a 24th column, `housing_label`. Apply the rules in order and take the first that matches. The thresholds are provisional until the flagged hexes have been checked on a map. The labels describe the housing, not the residents.

| Order | `housing_label` | Rule | What `price_m2` describes |
| --- | --- | --- | --- |
| 1 | student or co-living | `median_floor_area` under 35 m² | The few ordinary homes nearby, not most of the housing. |
| 2 | social housing | `pct_social_rent` 40% or more | The market value of the location, not the estate or its residents. Use `tenure_contrast` for boundaries. |
| 3 | new development | `pct_new_build` 30% or more and `pct_flats` 70% or more | New-build prices, which carry a premium. Residents are likely recent arrivals. |
| 4 | private rented | `pct_private_rent` 40% or more | Broadly usable. Residents change often. |
| 5 | owner-occupied | `pct_owner_occ` 60% or more and `flag_low_coverage` blank | Most residents' homes. |
| 6 | mixed | none of the above | The owner-occupied part. Check `price_spread`. |

## Presentation

Three outputs, all built from the one hex table.

1. **Hex table:** the 24 columns, one row per residential hex, keyed by hex ID so it joins to the other Safer Streets features.
2. **Map layers,** one per column:
   - `price_m2` on a log colour scale, with `flag_low_coverage` hexes hatched and `price_m2_source = nbhd` hexes given a dashed outline;
   - `pct_social_rent` and `pct_private_rent`;
   - `price_contrast` and `tenure_contrast`;
   - `housing_label`, as categories.
3. **Hex profile card** for a selected hex, written out from the columns. Illustrative example: "£4,210 per m² (from 23 sales in this hex). Tenure: owner-occupied 45%, private rent 30%, social rent 25%. Homes: median 68 m², 60% flats. Low sales coverage: 4% of homes sold in five years. Label: mixed."

The flag thresholds (5%, 3%, 1.25, 0.8) were chosen from the test areas below, where they flag roughly the lowest 15% of hexes on `sales_coverage` and the highest 10% on `size_ratio`. They can be changed.

## Evidence from test areas

A five-year window gives enough sales for most hexes, and falling back to the neighbourhood N(h) covers almost all of the rest. Tested on a 7.5 × 5 km box over Tower Hamlets and a 16 × 14 km box over inner Leeds, using category A sales from 2019 to 2026. A residential hex is one with at least 50 EPC dwellings.

| Measure | Tower Hamlets | Inner Leeds |
| --- | --- | --- |
| Properties sold, 2019–26 | 27,669 | 47,015 |
| Sold properties with UPRN and floor area | 87.7% (flats 87.0%) | 97.5% (flats 94.0%) |
| Residential hexes | 259 | 1,071 |
| Median sales per hex, 3 years | 23 | 12 |
| Median sales per hex, 5 years | 42 | 21 |
| Median sales per hex, 8 years | 67 | 36 |
| Hexes with under 10 sales, 3 / 5 / 8 years | 14.7% / 7.7% / 3.5% | 36.3% / 15.3% / 7.7% |
| Median sales per neighbourhood N(h), 5 years | 316 | 147 |
| Neighbourhoods with under 30 sales, 5 years | 0% | 1.1% |
| Median sales\_coverage (sales in 5 years ÷ EPC homes) | 8.4% | 15.0% |
| Hexes with coverage under 5% (share of dwellings in them) | 17.8% (18.6%) | 14.4% (20.9%) |
| Hexes with coverage under 3% | 5.0% | 8.0% |
| Median size\_ratio | 1.03 | 1.04 |
| Hexes with size\_ratio above 1.25 | 18 | 102 |

The two flags pick out mostly different hexes (correlation −0.16 in Tower Hamlets, −0.28 in Leeds), so both are kept. The most extreme Tower Hamlets case had 1,358 EPC dwellings with a median of 30 m², while the 44 homes sold there had a median of 76 m². Several Leeds hexes had 400–640 EPC dwellings and no sales in five years. These have not yet been checked on a map.

## Limitations

- **Prices describe housing, not people.** A high £/m² says the location is valued by the market, not that the residents are affluent.
- **The price index is local-authority wide.** Faster or slower change within part of a local authority is not captured. The five-year window keeps this small.
- **Floor area comes from the latest certificate,** which can postdate the sale (for example after an extension).
- **The EPC register misses long-held owner-occupied homes.** Rented shares run high, EPC dwelling counts run low, and median floor area in settled suburbs runs slightly low, so some size-mismatch flags there will be false alarms.
- **Tenure is as recorded on the latest certificate,** which may be years old. Some certificates record tenure as unknown.
- **Discounted Right to Buy sales are not in the Price Paid data.** Ex-council homes bought by tenants and never resold will count as never sold.
- **Sales that could not be matched to a UPRN** (about 12% in Tower Hamlets, mostly flats) also count as never sold, pushing that share up where there are many flats.
- **Demolished homes can stay on the EPC register,** for example after estate regeneration.
- **Student halls and shared houses** can appear as one record or many, depending on how they were assessed.

## Build steps

- [ ] Open one EPC bulk CSV and confirm the header includes `tenure`, `transaction_type`, `property_type` and `built_form`.
- [ ] Add those columns to `condense_csv` and rebuild the EPC lookup, keeping each UPRN's latest certificate (needs the EPC API token, so runs on Sam's machine).
- [ ] Download Price Paid files for 2007–2010, so the never-sold share covers the whole period EPCs have existed.
- [ ] Download the UK HPI full file and adjust each sale to current prices by local authority and property type.
- [ ] Add hex assignment (same lattice as the `osm_land_use` notebook) and the 24 columns as a new section of `house_prices_map.py`.
- [ ] Map the flagged hexes in the two test areas and check a sample against what is on the ground.
- [ ] Once only, compare the EPC social-rent share with Census 2021 tenure ([TS054](https://www.nomisweb.co.uk/datasets/c2021ts054)) to confirm it ranks areas in the same order.
- [ ] Run for all of England and Wales, region by region if memory is tight.
