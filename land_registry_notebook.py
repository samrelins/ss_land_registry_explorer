import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Housing from house sales and EPCs",
    css_file="custom.css",
)

with app.setup(hide_code=True):
    import hashlib
    import io
    import os
    import shutil
    import time
    import zipfile
    from datetime import date
    from pathlib import Path

    import duckdb
    import geopandas as gpd
    import httpx
    import marimo as mo
    import numpy as np
    import polars as pl
    import shapely
    from dotenv import dotenv_values
    from lonboard import Map, ScatterplotLayer
    from lonboard.view_state import MapViewState
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    # Where the data lives: all in data/ next to the notebook (see "Paths, downloads and caching" in the Reference).
    ROOT = Path(mo.notebook_dir() or Path.cwd())
    RAW = ROOT / "data" / "raw"
    PPD_DIR = RAW / "price_paid"  # HMLR yearly sales CSVs
    CODEPOINT_DIR = RAW / "code_point_open"  # OS postcode centres
    OS_UPRN_DIR = RAW / "os_open_uprn"  # OS UPRN coordinates (zip)
    HPI_DIR = RAW / "uk_hpi"  # UK House Price Index full file (monthly CSV)
    PROCESSED = ROOT / "data" / "processed"  # compact files derived from the raw ones
    EPC_LOOKUP = PROCESSED / "epc_lookup.parquet"  # every EPC certificate: address, UPRN and the columns below
    # The EPC columns the lookup keeps (see "EPC lookup" in the Reference). A lookup missing any of them is
    # rebuilt automatically (the old one is used until the new one is ready).
    EPC_COLUMNS = ["postcode", "address1", "address2", "address3", "uprn", "floor_area", "lodged",
                   "la_code", "tenure_raw", "reason_raw", "property_type", "built_form", "age_band",
                   "floor_level", "rooms", "heated_rooms"]
    EPC_LOOKUP_VERSION = 2
    OS_UPRN_PARQUET = PROCESSED / "os_open_uprn.parquet"  # UPRN -> easting, northing
    SALES_LOOKUP = PROCESSED / "sales_by_uprn.parquet"  # every sale since SALES_FROM_YEAR, by UPRN
    SALES_FROM_YEAR = 2007  # the year before EPCs began
    # Prices: every sale from this year on is loaded (EPCs, and so floor areas, became compulsory for every
    # sale in October 2008). Fixed rather than a control: see *Load the data*.
    PRICES_FROM_YEAR = 2008
    # §1b, filling in prices for homes that haven't sold (see "Filling in prices" in the Reference).
    IMPUTE_MIN_POSTCODE = 2   # sales of the same type in the postcode needed to use the postcode
    IMPUTE_K = 10             # nearest sales used otherwise
    IMPUTE_MIN_K = 3          # ... of which at least this many within IMPUTE_MAX_M
    IMPUTE_MAX_M = 1000       # metres
    IMPUTE_HALF_LIFE = 10     # years: a sale this old counts half as much as one this year
    SOCIAL_BANDS = (0.25, 0.5)  # postcode social-rent shares splitting the three tenure-mix bands
    SOCIAL_BAND_NAMES = ("under 25%", "25–50%", "50% or more")
    # How a §1b price was found (price_source), in order of preference.
    PRICE_SOURCES = ("sale", "postcode", "nearby, same tenure mix", "nearby, any tenure mix", "none")
    EPC_WORK = ROOT / "data" / "tmp" / "epc_build"  # TEMPORARY files while building the EPC lookup
    ENV_FILE = ROOT / ".env"  # holds your EPC_API_TOKEN (git-ignored)

    # HM Land Registry publishes one CSV per year (no header row).
    PPD_URL = "https://price-paid-data.publicdata.landregistry.gov.uk/pp-{year}.csv"
    # The UK House Price Index "full file": one CSV per monthly release, named after its latest month (YYYY-MM).
    HPI_URL = ("https://publicdata.landregistry.gov.uk/market-trend-data/house-price-index-data/"
               "UK-HPI-full-file-{month}.csv")
    HPI_EW = "K04000001"  # the England & Wales series, the last-resort fallback
    # Ordnance Survey download API: metadata (incl. md5) and the file itself, for each product.
    CODEPOINT_META_URL = "https://api.os.uk/downloads/v1/products/CodePointOpen/downloads"
    CODEPOINT_FILE_URL = CODEPOINT_META_URL + "?area=GB&format=CSV&redirect"
    OS_UPRN_META_URL = "https://api.os.uk/downloads/v1/products/OpenUPRN/downloads"
    OS_UPRN_FILE_URL = OS_UPRN_META_URL + "?area=GB&format=CSV&redirect"
    # The EPC register's developer API (needs your bearer token): used to fetch the bulk file.
    EPC_API_BASE = "https://api.get-energy-performance-data.communities.gov.uk"

    # The "district" choice in §1 that means everywhere.
    ALL_EW = "(ALL ENGLAND & WALES)"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Housing in England & Wales from house sales and energy certificates

    This notebook builds a picture of the housing in each part of England and Wales, what it is worth and what
    kind of housing it is, to sit alongside the other Safer Streets features. It uses two open datasets that are
    recorded **per address** and updated monthly: HM Land Registry's record of every house sale, and the register
    of Energy Performance Certificates (EPCs).

    It is built up one analysis at a time. **§1** puts every home on a map, one pin per property, with its sale
    price where it has sold: the base that later analyses build on. **§1b** fills in a price for the homes that
    haven't sold, from the sales around them, and maps actual and estimated prices together.

    ## How the notebook is laid out

    - **Load the data**, just below: loads every sale since 2008. The first run downloads and prepares
      everything it needs (a few GB, mostly download time); after that it is fast.
    - **Each analysis** is a short description, one cell of controls, and its outputs.
    - **Reference**, at the bottom: the code behind every step, with an explanation of each, which the
      analyses share. You don't need to read it to use the analyses.

    ## Changing things

    The controls change what an analysis shows. To change *how* something is worked out (the address matching,
    the columns kept from the EPCs, how pins are placed), ask your coding agent (Claude Code or Codex), naming
    the function from the table at the top of the Reference, and have it run
    `uv run marimo check house_prices_map.py` afterwards.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Every sale from PRICES_FROM_YEAR to today (see below). Kept as a pair so the cells that print it still work.
    years = (PRICES_FROM_YEAR, date.today().year)
    mo.md(rf"""
    ---

    # Load the data

    **Every sale from {PRICES_FROM_YEAR} to today is loaded**, about 17 million in England and Wales, adjusted to
    today's prices. {PRICES_FROM_YEAR} is when Energy Performance Certificates became compulsory for every sale, so
    from then on almost every sold home has a floor area and a £/m². The first run downloads the yearly files
    (about 150 MB each). The current year only has the sales registered so far (HM Land Registry publishes a few
    weeks behind).

    **Why so far back, and not a choice of years.** Older sales are noisier once adjusted to today (the price index
    is for the whole local authority, and homes change), but there are far more of them. On a social-housing estate
    a short window can leave one sale for twenty homes, where the full window gives five. §1b fills in values for
    homes that haven't sold from the sales around them, and more sales nearby does more for it than more recent
    ones. It also gives older sales less weight. Tested in Wakefield: of the homes not sold since {PRICES_FROM_YEAR}
    in postcodes that are mostly social housing, 72% have a sale in their own postcode in the full window, against
    49% since 2023.
    """)
    return (years,)


@app.cell(hide_code=True)
def _(fetch_hpi, load_postcodes, prepare_lookups):
    # The location lookups and the price index: downloaded and built once, then reused. They don't depend on
    # the years.
    lookups = prepare_lookups()
    postcodes = load_postcodes(lookups["codepoint"])
    hpi_file = fetch_hpi()
    return hpi_file, lookups, postcodes


@app.cell(hide_code=True)
def _(fetch_price_paid, lookups, match_uprns):
    # Every sale since 2007 by UPRN, for tenure (see "Sales history lookup"): from 2007, a year earlier than the prices.
    sales_lookup = ensure_sales_lookup(fetch_price_paid, match_uprns, exact=lookups["exact"])
    return (sales_lookup,)


@app.cell(hide_code=True)
def _(
    TOKEN_HELP,
    fetch_price_paid,
    hpi_file,
    lookups,
    postcodes,
    sales_lookup,
    years,
):
    con = load_sales(fetch_price_paid(*years))
    ref_month = load_hpi(con, hpi_file)
    adjust_prices(con, postcodes, ref_month)
    ref_label = ref_month.strftime("%b %Y")  # e.g. "Sep 2026": the month prices are adjusted to

    _by_year = con.sql(
        "SELECT year(date), count(*), median(price), median(adj_price) FROM ppd GROUP BY 1 ORDER BY 1"
    ).fetchall()
    _total = sum(_r[1] for _r in _by_year)
    _years_md = "\n".join(
        f"  - {_y}: {_n:,} sales, median £{_m:,.0f} (£{_a:,.0f} at {ref_label} prices)"
        for _y, _n, _m, _a in _by_year
    )
    _series = dict(con.sql("SELECT hpi_series, count(*) FROM ppd GROUP BY 1").fetchall())
    _parts = [mo.md(
        f"- **{_total:,} sales loaded** (those with a postcode):\n{_years_md}\n"
        f"- Prices adjusted to **{ref_label}**, the latest month of the UK House Price Index. "
        f"{hpi_coverage(_series)}\n"
        f"- Postcode-level locations ready (OS Code-Point Open).\n"
        f"- {lookups['message']}\n"
        f"- {sales_lookup['message']}"
    )]
    if not lookups["exact"]:
        _parts.append(mo.accordion({"How to set up exact locations (EPC API token)": TOKEN_HELP}))
    mo.callout(mo.vstack(_parts), kind="success" if lookups["exact"] else "warn")
    return con, ref_label


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    ---

    # 1. Homes on a map: sales and the EPC register

    **What this does.** Puts one pin on the map for **every home** in a local authority: every home sold
    since 2008, plus every home in the Energy Performance Certificate (EPC) register. A home needs an EPC
    when it is built, sold or **let**, so the register also covers most rented homes, which rarely appear in the
    sales data. Pins can be coloured by **tenure** (owner-occupied, private rent, social rent), property type,
    size, rooms, age or price. Click a pin to see its address, tenure and the certificate it came from, the
    home's type, age, floor area and rooms, its EPC history (e.g. a private let in 2012, then sold to an
    owner-occupier in 2020), and for sold homes the latest price, that price adjusted to today's prices with the UK
    House Price Index, sale history and how precisely it is located.

    **Reading tenure.** Tenure is as recorded on the home's latest certificate that records one, which may be
    years old; the details box says when, and warns when the home has sold since. The register misses homes not
    sold, let or built since 2008 (mostly long-held owner-occupied homes), so **renting looks more common than it
    is**, though social renting can be understated on settled estates. Compare areas with each other rather than
    reading the shares as true percentages. See *Every home: the
    EPC register* in the Reference.

    **How it works.**
    """),
        mo.Html("""
    <div style="display:flex;flex-wrap:wrap;align-items:stretch;gap:6px;font-size:13px;line-height:1.4">
      <div style="flex:1;min-width:130px;border:1px solid #999;border-radius:6px;padding:8px">
        <b>1. Sales</b><br>HM Land Registry: every sale's price, date and address, but no location
      </div>
      <div style="align-self:center;font-size:20px;color:#888">→</div>
      <div style="flex:1.2;min-width:150px;border:1px solid #999;border-radius:6px;padding:8px">
        <b>2. Matched to an EPC</b><br>same postcode, same address → the property's ID (its <b>UPRN</b>)
      </div>
      <div style="align-self:center;font-size:20px;color:#888">→</div>
      <div style="flex:1.4;min-width:170px;border:1px solid #999;border-radius:6px;padding:8px">
        <b>3. Located</b>
        <div style="margin-top:4px;border-left:3px solid #2e86c1;padding:2px 8px">matched: the UPRN's own coordinate, <b>exact</b> (OS Open UPRN)</div>
        <div style="margin-top:4px;border-left:3px solid #e67e22;padding:2px 8px">not matched: the postcode centre, <b>approximate</b> (OS Code-Point Open)</div>
      </div>
      <div style="align-self:center;font-size:20px;color:#888">→</div>
      <div style="flex:1;min-width:130px;border:1px solid #999;border-radius:6px;padding:8px">
        <b>4. One pin per property</b><br>repeat sales grouped; the pin shows the latest price
      </div>
    </div>
    """),
        mo.md(r"""
    The sales data records what each property sold for but only its address, not where it is. Every property in
    Britain has a permanent ID, its **UPRN**, and Ordnance Survey publishes the coordinates of every UPRN. The sales
    data doesn't carry UPRNs, but energy certificates do, and most homes have one because a certificate is needed
    to sell. So the notebook matches each sale's address to a certificate address in the same postcode to find its
    UPRN, and with it an **exact, building-level** location. Sales that can't be matched are placed at the centre of
    their postcode, which is only right to roughly the street. Repeat sales of a property are grouped into one pin,
    using the UPRN to recognise the same property where there is one. The details box says which kind of location
    every pin has. The Reference explains each step, and why these datasets.

    **How to use it.** Set the controls below; the map redraws.

    - **Local authority**: as it is today (homes are placed in one by their postcode), or `(ALL ENGLAND &
      WALES)`. A browser can draw a few hundred thousand pins but not millions, so if there are more homes than
      **Maximum pins**, a random sample is drawn.
    - **Homes shown**: *every home* (sold homes plus the EPC register), or *only homes sold* since 2008
      (the sales-only view; sold homes still show their EPC details).
    - **Property types**: detached, semi, terraced, flats, other. For sold homes this is the type on the sale;
      for the rest it comes from the EPC (property type and built form). *Other / not recorded* includes park
      homes and the few houses whose EPC doesn't say detached, semi or terraced.
    - **Include additional (category B) sales**: off by default. These are less representative of the open market
      (repossessions, sales to companies, buy-to-lets bought with a mortgage, …).
    - **Use exact locations**: match addresses to EPCs as described above. Untick to use postcode centres only
      (only with *only homes sold*: showing every home needs the match, to recognise sold homes in the register).
    - **Spread pins that share a location**: properties on the same spot (a whole postcode centre, or the flats
      in one building) are fanned out a few metres so each keeps its own pin. Untick to see them stacked.
    - **Unsold homes: only if their latest EPC is from**: leave out homes not sold since 2008 whose
      latest certificate is older than this year, since their tenure is likelier to be out of date. 2008 keeps all.
    - **Colour by**: what the pin colour shows:
      - *tenure* (the default): owner-occupied, private rent or social rent, from the EPC; for new builds whose
        certificates don't say, inferred from their sales since 2007 (latest bought by a private buyer →
        owner-occupied; bought new by a company or never sold → *rented, sector unknown*, dark grey). Light grey where
        nothing says (homes with no EPC, and the few left). The details box says where each tenure came from;
      - *property type*: detached or semi, terraced, flat or maisonette;
      - *price at today's prices*: the latest sale, adjusted to the latest month of the UK House Price Index, so a
        2015 sale and a 2025 sale are compared like for like (see *Adjusting prices to today* in the Reference);
        and *price as paid*;
      - *£/m² at today's prices* and *£/m² as paid*: the price divided by the floor area on the home's EPC at
        the time of the sale;
      - *floor area*, *habitable rooms*, *age of building* (the middle of the EPC's construction age band) and
        *year of latest EPC*.

      Price colourings only apply to sold homes, so with *every home* the others are grey.

    On the map: **⌘ + scroll** (Ctrl + scroll on Windows, or pinch) to zoom, **drag** to pan, **click** a pin for its
    details (click empty map or press Esc to close them). Numbers are
    coloured on a ramp stretched over the 2nd to 98th percentile of the pins shown, on a log scale for prices,
    £/m² and floor area (so a £2M house doesn't wash out everything else).

    > **Heads-up on size:** the address matching runs over *every* sale in your selection, and *every home*
    > reads the whole EPC register for the area, not just the pins drawn. A single local authority takes about
    > ten seconds, most of it reading the 17 million sales since 2008. `(ALL ENGLAND & WALES)` matches all of
    > them: three years of sales alone took about 45 s and 9 GB of memory, so the full window needs several
    > times that, more than most laptops have. Work one local authority at a time.
    """),
        mo.accordion({
            "How accurate are the pins?": mo.md(r"""
    - **Exact pins** sit on the building's own coordinate. Tested on all 2023–25 sales in England and Wales, about
      **96%** of properties matched to a UPRN (flats lower, about 90%). The matched location was a median **38 m**
      from its postcode centre (99% within about 240 m; 0.16% over 500 m), as you'd expect if the matches are
      right. Because the postcode must agree, a wrong match can only ever be wrong *within the same postcode*.
    - **Approximate pins** use the postcode centre. A postcode covers about 15 homes, so these are right to
      roughly the street. Postcodes that have since been retired can't be placed at all (under 0.5% of sales in
      the years tested) and are left off the map.
    - **Spreading** places pins that share a spot on a small spiral around it: 5 m apart for postcode-level pins,
      2.5 m for flats sharing one building's coordinate, ordered by street and house number so neighbours land
      near each other. It only separates the pins; it doesn't make them more accurate.
    - Full limitations and licence terms are at the end of the Reference.
    """)
        }),
    ])
    return


@app.cell(hide_code=True)
def _(con, lookups, ref_label):
    # Local authorities as they are today (the UK HPI's list): name -> ONS code.
    _areas = dict(con.execute(
        "SELECT area_name, area_code FROM hpi_areas ORDER BY area_name"
    ).fetchall())
    district = mo.ui.dropdown(
        options={ALL_EW: ALL_EW, **_areas},
        value="CAMBRIDGE" if "CAMBRIDGE" in _areas else next(iter(_areas)),
        label="Local authority", searchable=True,
    )
    _show_options = {"Every home (EPC register + sales)": "all", "Only homes sold since 2008": "sold"}
    if not lookups["homes"]:
        _show_options = {"Only homes sold since 2008": "sold"}
    show = mo.ui.radio(options=_show_options, value=next(iter(_show_options)), label="Homes shown",
                       inline=True)
    ptypes = mo.ui.multiselect(
        options={"Detached": "D", "Semi-detached": "S", "Terraced": "T",
                 "Flat / maisonette": "F", "Other / not recorded": "O"},
        value=["Detached", "Semi-detached", "Terraced", "Flat / maisonette"],
        label="Property types",
    )
    include_b = mo.ui.checkbox(value=False, label="Include additional (category B) sales")
    use_exact = mo.ui.checkbox(
        value=lookups["exact"], disabled=not lookups["exact"],
        label="Use exact locations (EPC → UPRN match)",
    )
    spread = mo.ui.checkbox(value=True, label="Spread pins that share a location")
    min_epc_year = mo.ui.dropdown(
        options={("2008 (all)" if _y == 2008 else f"{_y} or later"): _y
                 for _y in range(2008, date.today().year + 1)},
        value="2008 (all)", label="Unsold homes: only if their latest EPC is from",
    )
    _colour_options = {  # label -> column of `all_homes` (see COLOUR_OPTIONS)
        "Tenure (EPC)": "tenure",
        "Property type": "ptype_group",
        f"Price at today's prices ({ref_label})": "latest_adj_price",
        "Price as paid": "latest_price",
        f"£/m² at today's prices ({ref_label})": "adj_price_m2",
        "£/m² as paid": "price_m2",
        "Floor area (latest EPC)": "floor_area",
        "Habitable rooms": "rooms",
        "Age of building": "build_year",
        "Year of latest EPC": "epc_year",
    }
    colour_by = mo.ui.dropdown(
        options=_colour_options,
        value="Tenure (EPC)" if lookups["homes"] else f"Price at today's prices ({ref_label})",
        label="Colour by",
    )
    max_pins = mo.ui.slider(
        start=10_000, stop=1_000_000, step=10_000, value=200_000,
        label="Maximum pins", show_value=True, debounce=True,
    )
    mo.vstack([
        district, show, ptypes,
        mo.hstack([include_b, use_exact, spread], justify="start"),
        min_epc_year,
        colour_by,
        max_pins,
    ])
    return (
        colour_by,
        district,
        include_b,
        max_pins,
        min_epc_year,
        ptypes,
        show,
        spread,
        use_exact,
    )


@app.cell(hide_code=True)
def _(
    con,
    district,
    include_b,
    lookups,
    match_uprns,
    ptypes,
    sales_lookup,
    selection_filter,
    show,
    use_exact,
):
    # Match addresses, group sales into properties and summarise the EPC register's homes. Kept apart from the
    # map cells so that changing the pin count, colour or spreading doesn't redo the matching. Showing every
    # home needs the UPRN matching (to join sold homes to their EPCs), so it is always on then.
    _where = selection_filter(district.value, ptypes.value, include_b.value)
    _exact = bool((use_exact.value or show.value == "all") and lookups["exact"])
    with mo.status.spinner(title="Matching addresses, grouping sales and reading the EPC register…"):
        match_stats = match_uprns(con, _where, exact=_exact)
        props = properties(con, _where)
        epc_homes(con, district.value, available=lookups["homes"], sales=sales_lookup["ready"])
    return match_stats, props


@app.cell(hide_code=True)
def _(con, min_epc_year, props, ptypes, show):
    homes = all_homes(con, props, ptypes.value, min_epc_year.value, sold_only=show.value == "sold")
    return (homes,)


@app.cell(hide_code=True)
def _(
    colour_by,
    homes,
    homes_map,
    homes_view,
    map_state,
    match_stats,
    max_pins,
    postcodes,
    ref_label,
    spread,
    years,
):
    _sampled = homes.height > max_pins.value
    _drawn = homes.sample(max_pins.value, seed=0) if _sampled else homes
    _located, _n = locate(_drawn, postcodes, spread=spread.value)
    _years = f"since {years[0]}"
    # Re-zoom only when the set of homes changes (area, filters), not when the colour or spreading does.
    _refit = map_state.get("homes") is not homes
    map_state["homes"] = homes
    _legend = homes_map(homes_view, _located, ref_label, _years, colour_by=colour_by.value,
                        colour_label=colour_by.selected_key, refit=_refit)

    # Headline numbers, all as shares of the pins on the map.
    _pins = max(_located.height, 1)
    _sold = int(_located["sold"].sum()) if _located.height else 0
    _ten = dict(_located.group_by("tenure").len().iter_rows()) if _located.height else {}
    _sectors = ("Owner-occupied", "Private rent", "Social rent")
    _known = max(sum(_ten.get(k, 0) for k in _sectors), 1)
    _stats = mo.hstack([
        mo.stat(f"{_located.height:,}", label="Homes on the map",
                caption=f"random sample of {homes.height:,}" if _sampled else "every home selected"),
        mo.stat(f"{_sold / _pins:.1%}", label=f"Sold {_years}"),
        mo.stat(f"{_ten.get('Owner-occupied', 0) / _known:.0%} · {_ten.get('Private rent', 0) / _known:.0%} · "
                f"{_ten.get('Social rent', 0) / _known:.0%}",
                label="Owner · private rent · social rent",
                caption=f"of the {_known / _pins:.0%} with a known tenure; "
                        f"{_ten.get('Rented, sector unknown', 0) / _pins:.0%} more rented, sector unknown"),
        mo.stat(f"{_n['exact'] / _pins:.1%}", label="Exact location",
                caption=f"{_n['postcode'] / _pins:.1%} postcode-level"
                + (f"; {_n['none']:,} more had no location" if _n["none"] else "")
                if match_stats["exact"] else "exact locations off"),
    ], justify="start", gap=2)

    # Price-index coverage (sold homes only): nearly always ~100% local authority + property type, so only speak
    # up when it isn't (e.g. the Isles of Scilly, the City of London's houses, or property type O switched on).
    _sold_pins = _located.filter(pl.col("sold")) if _located.height else _located
    _series = dict(_sold_pins.group_by("hpi_series").len().iter_rows()) if _sold_pins.height else {}
    _precise = _series.get("LA · type", 0) / max(_sold_pins.height, 1)
    _hpi_note = (
        mo.callout(mo.md(f"**Adjusted prices on this map are less local than usual.** Of the sold homes shown, "
                         f"{hpi_coverage(_series)}"), kind="warn")
        if _sold_pins.height and _precise < 0.99 else None
    )
    mo.vstack([_x for _x in (_stats, _hpi_note, _legend) if _x is not None])
    return


@app.cell(hide_code=True)
def _(new_map):
    # The §1 map, made once: the cell above swaps its layer on each change, rather than building a new map
    # (each new map takes two of the browser's ~16 WebGL contexts; see *Drawing the map*).

    homes_view = new_map([], height=700,  # starts over England & Wales until the first pins are drawn
                         view_state=MapViewState(longitude=-2.0, latitude=52.6, zoom=5.5))
    map_state = {"homes": None}  # the homes last drawn, to tell when to re-zoom
    homes_view
    return homes_view, map_state


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    ### ⚠️ Known problem with this view: sales are not a fair sample of the housing stock

    *Recorded 1 Dec 2026. An open issue, still being worked through; later sections will build on it.*

    **What we noticed.** Wakefield (an area we know well) is the smell test. New-build estates stand out as dense
    clusters of pins. The older housing right next to them, often more deprived and covering a similar number of
    homes, has only a scattering of pins. The map shows where houses **sold**, not where houses **are**.

    **Why it happens.**

    - **Turnover differs by type of housing.** Every new-build sells at least once (its first sale), and new
      estates resell often in their first 5–10 years. Older terraces, ex-council stock and homes owned by the same
      people for a long time sell rarely.
    - **Some homes never sell.** Social-rent homes have no market price, so they're missing from this data, and
      they're concentrated in the more deprived areas.
    - **Anything averaged over these pins is weighted by sales, not by homes.** A naive per-area average or median
      would over-weight new builds. Where a popular estate sits beside older, poorer stock, the result looks like one
      fairly valuable area with a few cheap outliers, rather than two neighbourhoods of similar size with very
      different values. That understates exactly the local price gaps we care about.
    - **Big areas make it worse.** LSOAs (about 650 households) often straddle both sides of an estate boundary.

    **So:** use this map to look at individual sales, **not** to estimate the typical value of an area or the gaps
    between areas. §1b is a first answer: it estimates a value for the homes that haven't sold, so the whole
    housing stock can be mapped.
    """), kind="warn")
    return


@app.cell(hide_code=True)
def _(ref_label):
    p_sales = mo.ui.switch(value=True, label="Actual sales")
    p_estimates = mo.ui.switch(value=True, label="Estimated values")
    p_colour = mo.ui.dropdown(
        options={f"Value at today's prices ({ref_label})": "est_value",
                 f"£/m² at today's prices ({ref_label})": "est_price_m2",
                 "How the price was found": "price_source"},
        value=f"Value at today's prices ({ref_label})", label="Colour by",
    )
    mo.vstack([
        mo.md(rf"""
    ---

    ## 1b. Filling in prices for homes that haven't sold

    **What this does.** §1 shows prices only for homes that sold, and on estates of social or long-held homes that
    is a small minority (see the warning above). This section gives **every home** a value at today's prices: its
    own sale if it has sold since {PRICES_FROM_YEAR}, otherwise an **estimate** from the sales around it. The map
    shows actual and estimated prices on one colour scale, so the value of the whole housing stock can be seen,
    not just the part that sells.

    **How a home that hasn't sold is estimated**, using the first rule that applies:

    1. **Same postcode**: at least {IMPUTE_MIN_POSTCODE} sales of the same type (house or flat) in its postcode.
       Their median £/m² is multiplied by the home's floor area from its EPC.
    2. **Nearby sales, same tenure mix**: the {IMPUTE_K} nearest sales of the same type in postcodes with a similar
       share of social housing (under 25%, 25–50%, 50% or more), within {IMPUTE_MAX_M / 1000:g} km. This keeps an
       estate home from being valued off the private estate next door.
    3. **Nearby sales, any tenure mix**, where there are too few of those.
    4. Otherwise **no estimate** (grey).

    Recent sales count more than old ones: a sale from {IMPUTE_HALF_LIFE} years ago counts half as much. Street
    names were tried and dropped, as estate roads often run across the boundary between two estates. The
    Reference (*Filling in prices for homes that haven't sold*) explains the rules and the tests behind them, and
    the check at the end of this section measures how well they do in the selected local authority.

    **How to use it.** This section follows §1's **local authority**, **property types** and **category B**
    choices (but always shows every home, whatever §1's *Homes shown*), and runs for one local authority at a
    time. Below:

    - **Actual sales** and **Estimated values**: switch each on and off. Colours keep the same meaning when you
      do (the scale is fixed over all the area's homes), so switching estimates off shows the sales-only
      picture, and on shows it "washed" over the whole stock. Homes with no estimate count as estimated values.
    - **Colour by**: value, £/m², or *how the price was found* (one colour per rule).

    Actual sales have a dark ring (visible once you zoom in), so they stand out from estimates while the colour
    still shows the price. Click a home for its details: an estimate says how many sales it came from, how far away and from which
    years, and is marked ≈.

    > **Read estimates as rough.** Tested on homes that did sell in Wakefield, an estimate is typically 10–15%
    > out, more in estates with no sales of their own. And on estates the only sales are mostly Right to Buy
    > resales, probably the better homes, so estimates there are more likely too high than too low.
    """),
        mo.hstack([p_sales, p_estimates], justify="start", gap=2),
        p_colour,
    ])
    return p_colour, p_estimates, p_sales


@app.cell(hide_code=True)
def _(con, district, lookups, postcodes, props, ptypes, spread):
    mo.stop(district.value == ALL_EW,
            mo.callout(mo.md("§1b runs for one local authority at a time: choose one in §1."), kind="info"))
    mo.stop(not lookups["homes"],
            mo.callout(mo.md("§1b needs the EPC lookup (see *Load the data*)."), kind="warn"))
    with mo.status.spinner(title="Estimating prices for homes that haven't sold…"):
        _homes = all_homes(con, props, ptypes.value, PRICES_FROM_YEAR, sold_only=False)
        _located, _ = locate(_homes, postcodes, spread=spread.value)
        imputed = impute_prices(_located, social_shares(con))
    return (imputed,)


@app.cell(hide_code=True)
def _(imputed):
    # The "wash": typical £/m² and value from sales alone against every home (sales + estimates), by the
    # postcode's tenure mix.
    _bands = {**dict(enumerate(SOCIAL_BAND_NAMES)), -1: "unknown"}
    _g = (
        imputed
        .with_columns(band=pl.col("tenure_band").replace_strict(_bands, default="unknown"))
        .with_columns(pl.lit("All homes").alias("all"))
    )

    def _summary(by):
        return _g.group_by(by).agg(
            pl.len().alias("Homes"),
            (pl.col("price_source") == "sale").mean().alias("sold"),
            pl.col("price_source").is_in(["postcode", "nearby, same tenure mix", "nearby, any tenure mix"])
            .mean().alias("estimated"),
            (pl.col("price_source") == "none").mean().alias("none"),
            pl.col("est_price_m2").filter(pl.col("sold")).median().alias("m2_sales"),
            pl.col("est_price_m2").median().alias("m2_all"),
            pl.col("est_value").filter(pl.col("sold")).median().alias("v_sales"),
            pl.col("est_value").median().alias("v_all"),
        ).rename({by: "Postcode social rent"})

    _t = pl.concat([_summary("band"), _summary("all")])
    _order = {k: i for i, k in enumerate([*SOCIAL_BAND_NAMES, "unknown", "All homes"])}
    _t = _t.sort(pl.col("Postcode social rent").replace_strict(_order, default=9))

    def _m(v):
        return f"£{v:,.0f}" if v is not None else ""

    def _chg(a, b):
        return f"{b / a - 1:+.0%}" if a and b else ""

    _rows = "\n".join(
        f"| {r['Postcode social rent']} | {r['Homes']:,} | {r['sold']:.0%} | {r['estimated']:.0%} | {r['none']:.0%} "
        f"| {_m(r['m2_sales'])} | {_m(r['m2_all'])} | {_chg(r['m2_sales'], r['m2_all'])} "
        f"| {_m(r['v_sales'])} | {_m(r['v_all'])} | {_chg(r['v_sales'], r['v_all'])} |"
        for r in _t.iter_rows(named=True)
    )
    wash_table = mo.md(
        "**Sales alone against every home**, by the postcode's share of social rent. *Median £/m²* and *median "
        "value* are at today's prices, from the homes that sold, then from every home with a value (sales and "
        "estimates).\n\n"
        "| Postcode social rent | Homes | Sold | Estimated | No estimate | Median £/m², sales | Median £/m², all "
        "| Change | Median value, sales | Median value, all | Change |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n" + _rows
    )
    return (wash_table,)


@app.cell(hide_code=True)
def _(
    SOURCE_LABELS,
    imputed,
    p_colour,
    p_estimates,
    p_sales,
    price_state,
    price_view,
    prices_map,
    ref_label,
):
    _shown = imputed.filter((pl.col("sold") & p_sales.value) | (~pl.col("sold") & p_estimates.value))
    _scale = imputed[p_colour.value].drop_nulls().to_numpy() if p_colour.value != "price_source" else None
    _refit = price_state.get("imputed") is not imputed
    price_state["imputed"] = imputed
    _legend = prices_map(price_view, _shown, ref_label, colour_by=p_colour.value,
                         scale=_scale, refit=_refit)
    _n = max(imputed.height, 1)
    _counts = dict(imputed.group_by("price_source").len().iter_rows())
    _est = sum(_counts.get(k, 0) for k in ("postcode", "nearby, same tenure mix", "nearby, any tenure mix"))
    mo.vstack([
        mo.hstack([
            mo.stat(f"{_shown.height:,}", label="Homes on the map", caption=f"of {imputed.height:,} in the area"),
            mo.stat(f"{_counts.get('sale', 0) / _n:.0%}", label="Actual sales",
                    caption=f"sold since {PRICES_FROM_YEAR}"),
            mo.stat(f"{_est / _n:.0%}", label="Estimated",
                    caption=" · ".join(f"{_counts.get(k, 0) / _n:.0%} {SOURCE_LABELS[k].split(': ')[1]}"
                                       for k in ("postcode", "nearby, same tenure mix", "nearby, any tenure mix"))),
            mo.stat(f"{_counts.get('none', 0) / _n:.1%}", label="No estimate"),
        ], justify="start", gap=2),
        _legend,
    ])
    return


@app.cell(hide_code=True)
def _(new_map):
    # The §1b map, made once and updated in place (see *Drawing the map* for why).

    price_view = new_map([], height=700, view_state=MapViewState(longitude=-2.0, latitude=52.6, zoom=5.5))
    price_state = {"imputed": None}  # the homes last drawn, to tell when to re-zoom
    price_view
    return price_state, price_view


@app.cell(hide_code=True)
def _(wash_table):
    wash_table
    return


@app.cell(hide_code=True)
def _():
    check_button = mo.ui.run_button(label="Run the check")
    mo.vstack([
        mo.md(r"""
    ### How good are the estimates here?

    The check hides each home that **did** sell and estimates it from the others, once hiding only that home and
    once hiding every sale in its postcode (like a pocket of homes with no sales). It compares these rules with
    plain nearest neighbours, the local authority median, and a regression model. *Error* is the typical miss,
    *bias* the average one (positive = too high). Watch the bias in the **50% or more** social-rent columns: that
    is where over-valuing estates shows up. It takes up to a minute. See *Checking the estimates* in the
    Reference.
    """),
        check_button,
    ])
    return (check_button,)


@app.cell(hide_code=True)
def _(check_button, imputed):
    mo.stop(not check_button.value, mo.md("*Press the button to run the check.*"))
    with mo.status.spinner(title="Hiding each sale and estimating it from the others…"):
        _t = check_imputation(imputed)
    mo.stop(_t is None, mo.md("Too few sales with a floor area to check."))
    mo.ui.table(_t, selection=None, pagination=False)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    # Reference: the code behind the sections

    The method as code. You don't need to read it to use the analyses. To change something, ask your coding agent
    (Claude Code or Codex), naming the function from this table.

    | Part | Main functions | Used by |
    |---|---|---|
    | Data sources | (why these datasets) | everything |
    | Paths, downloads and caching | `download`, `md5sum`, `fetch_os_product`, `fetch_price_paid`, `fetch_hpi` | Load the data |
    | EPC lookup | `build_epc_lookup`, `condense_csv` (the columns kept), `read_epc_token` | Load the data |
    | OS lookups | `ensure_os_uprn`, `load_postcodes`, `prepare_lookups` | Load the data |
    | Loading the sales | `load_sales` | Load the data, §1, §1b |
    | Adjusting prices to today | `load_hpi`, `adjust_prices` | Load the data, §1 |
    | Address matching | `selection_filter`, `match_uprns` | §1 |
    | One row per property | `properties` | §1 |
    | Sales history lookup | `ensure_sales_lookup` | §1 (tenure) |
    | Every home: the EPC register | `epc_homes` (tenure rules), `all_homes` | §1 |
    | Coordinates and spreading | `locate` | §1 |
    | Map rules | `new_map`: how every map behaves (zoom, no rotate, details on click) | every map |
    | Drawing the map | `homes_map`, `COLOUR_OPTIONS` | §1 |
    | Filling in prices for homes that haven't sold | `impute_prices` (the rules), `estimate_from_donors`, `price_frame` (tenure-mix bands), `social_shares`; settings `IMPUTE_*` and `SOCIAL_BANDS` in the setup block | §1b |
    | Checking the estimates | `check_imputation` | §1b |
    | Drawing the price map | `prices_map` | §1b |
    | Address lookup | (an interactive check of the matching) | checking |
    | Limitations and licences | | everything |

    ---

    ## Data sources

    We need two things: **what a property sold for**, and **where it is**. No single open dataset gives both, so
    the choice is really "best sales data" + "best way to attach a location to it".

    | Candidate | Has sale prices? | Has a location? | Verdict |
    |---|---|---|---|
    | **HM Land Registry Price Paid Data (PPD)** | ✅ every sale for value in England & Wales since 1995 (~30M rows), Open Government Licence, no login, updated monthly | ❌ only an address (postcode, house number/name, street, town) | **Use this for prices** |
    | HMLR UPRN / INSPIRE ID lookup tables | – | ✅ links a sale to a property ID, which *does* give exact coordinates | **Best long-term answer, but not usable yet:** HMLR only started publishing these from Aug 2026 and says they are **not back-dated** — new sales only |
    | **EPC register** (energy certificates) | ❌ (but has floor area) | ✅ every certificate has an address *and* a UPRN | **Use as the bridge:** match PPD addresses to EPC addresses → UPRN. Bulk file fetched via the register's API (needs a free GOV.UK One Login token) and condensed once into a small lookup (see *EPC lookup*). The public geo-coded copy on source.coop strips the addresses, so it can't be used. |
    | **OS Open UPRN** | ❌ | ✅ exact coordinates for ~41M properties, free, no login | **Use this for exact locations**, once we have a UPRN. No addresses in it, which is why the EPC bridge is needed |
    | **OS Code-Point Open** | ❌ | ✅ a coordinate for every *postcode* (centre of its delivery points), free, no login | **Fallback** for sales we can't match to a UPRN |
    | Rightmove / Zoopla / OnTheMarket | asking prices + sold prices | ✅ | Not open data; scraping breaches their terms |

    To compare sales from different years, prices are also adjusted to today with a house price index:

    | Candidate index | Local detail | Verdict |
    |---|---|---|
    | **UK House Price Index** (HMLR with ONS) | every local authority × property type (detached, semi, terraced, flat), monthly since 1995 | **Use this.** Built from these same Price Paid sales (mix-adjusted, so like-for-like homes), Open Government Licence, one ~35 MB CSV per monthly release. About two months behind today. |
    | Nationwide / Halifax indices | regions only | Built from each lender's own mortgage approvals, not all sales; too coarse |
    | Our own index from the sales loaded | as fine as we like | Possible later, but noisy in small areas and would need its own repeat-sales or hedonic model; the UK HPI already does this properly |

    ```
    Price Paid sale ──(address match)──▶ EPC certificate ──▶ UPRN ──▶ OS Open UPRN ──▶ exact location
          │
          └── no match? ──▶ postcode ──▶ Code-Point Open ──▶ postcode-centre location (approximate)
    ```

    ---

    ## Paths, downloads and caching

    Everything goes in `data/` next to this notebook (the paths are set in the hidden setup block at the top):
    `raw/` for downloaded files, `processed/` for the compact files derived from them. Downloads are cached, so
    each file is only fetched once.

    - `download` streams a file to disk with a progress bar. It writes to a temporary `.part` file and only
      renames it when the download finishes, so an interrupted download never leaves a half-written file that
      looks complete. An existing file is reused, or re-downloaded if older than `max_age_days`.
    - `fetch_price_paid` gets HMLR's `pp-<year>.csv` files, one per calendar year (~150 MB each; the complete
      1995→now file is 5.5 GB, so we only fetch the years asked for). The current year's file grows every month,
      so it is refreshed if more than a week old.
    - `fetch_os_product` gets an Ordnance Survey product (Code-Point Open, OS Open UPRN). The OS API publishes
      an md5 checksum, so a cached copy that doesn't match OS's current release is replaced, and every download
      is verified.
    - `fetch_hpi` gets the latest **UK House Price Index full file** (~35 MB CSV). HMLR publishes a new one each
      month, named after the latest month it covers (`UK-HPI-full-file-2026-09.csv`), so it looks for this month's
      name and works backwards to the newest that exists. It checks at most once a week, keeps only the newest
      release, and falls back to the cached copy if it can't get online.
    """)
    return


@app.cell(hide_code=True)
def _():
    def md5sum(path):
        h = hashlib.md5()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()


    def download(url, dest, label, max_age_days=None):
        """Download `url` to `dest` unless a fresh enough copy is already there."""
        if dest.exists():
            age_days = (time.time() - dest.stat().st_mtime) / 86400
            if max_age_days is None or age_days <= max_age_days:
                return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0)) or None
            with mo.status.progress_bar(total=total, title=f"Downloading {label}") as bar:
                with open(part, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        bar.update(increment=len(chunk))
        part.replace(dest)
        return dest


    def fetch_price_paid(first, last):
        """The HMLR Price Paid CSVs for calendar years first..last, downloading any that are missing."""
        this_year = date.today().year
        return [
            download(PPD_URL.format(year=y), PPD_DIR / f"pp-{y}.csv", f"Price Paid {y}",
                     max_age_days=7 if y >= this_year else None)
            for y in range(first, last + 1)
        ]


    def fetch_os_product(meta_url, file_url, dest, label):
        """Download an OS product's CSV zip to `dest`, checksum-verified against OS's current release."""
        meta = next(m for m in httpx.get(meta_url, timeout=30).json() if m["format"] == "CSV")
        if dest.exists() and md5sum(dest) != meta["md5"]:
            dest.unlink()  # our cached copy is an old release
        download(file_url, dest, label)
        assert md5sum(dest) == meta["md5"], f"{label} checksum mismatch"
        return dest


    def fetch_hpi(check_every_days=7, months_back=6):
        """The latest UK HPI full file (a local CSV path), downloading a newer release when there is one.

        The file is named after its latest month and there is no fixed "latest" link, so we try this month's
        name and then each earlier month in turn. At most once every `check_every_days`; if the check fails
        (offline, site down) the cached copy is used."""
        HPI_DIR.mkdir(parents=True, exist_ok=True)
        cached = sorted(HPI_DIR.glob("UK-HPI-full-file-*.csv"))  # YYYY-MM names sort in date order
        newest = cached[-1] if cached else None
        if newest and (time.time() - newest.stat().st_mtime) / 86400 <= check_every_days:
            return newest
        today = date.today()
        try:
            for k in range(months_back + 1):
                y, m = divmod(today.year * 12 + today.month - 1 - k, 12)
                name = f"UK-HPI-full-file-{y}-{m + 1:02d}.csv"
                if newest and name <= newest.name:
                    break  # nothing newer than what we have
                url = HPI_URL.format(month=f"{y}-{m + 1:02d}")
                if httpx.head(url, follow_redirects=True, timeout=30).status_code == 200:
                    path = download(url, HPI_DIR / name, f"UK House Price Index ({y}-{m + 1:02d})")
                    for old in cached:
                        old.unlink()  # keep only the latest release (each one revises recent months)
                    return path
        except httpx.HTTPError:
            if newest is None:
                raise
        if newest is None:
            raise RuntimeError(f"No UK HPI full file found for the last {months_back} months at {HPI_URL}")
        newest.touch()  # checked: still the latest, so don't check again for a while
        return newest

    return fetch_hpi, fetch_os_product, fetch_price_paid


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## EPC lookup

    The EPC register lists, for ~20 million homes, each certificate's *address* **and** its *UPRN*, and also its
    **floor area**. It is published as one huge bulk file (8 GB zip, ~98 GB unpacked, most of it
    "recommendations" we don't need). So the first time the notebook runs, `build_epc_lookup` does a **one-off
    build of a small lookup** from it:

    1. asks the EPC API for the bulk file (this is what the token is for) and downloads **only the
       `certificates` part (~5 GB)**, one year at a time, never storing the zip;
    2. unpacks each year and `condense_csv` keeps just the columns in `EPC_COLUMNS` of every certificate:
       **postcode, address lines, UPRN, floor area, lodgement date, local authority, tenure, why the certificate
       was made, property type, built form, construction age band, floor level and numbers of habitable and
       heated rooms**, throwing the rest away. Every certificate, not just the latest, so that each sale can use
       the floor area from its own time (see *One row per property*) and each home keeps its tenure history
       (see *Every home*);
    3. merges the years into `data/processed/epc_lookup.parquet`, sorted by postcode, a few hundred MB instead of
       ~98 GB, and deletes everything else.

    It takes a few minutes (mostly download time) and is never repeated. While it runs, the only files on disk are
    in **`data/tmp/epc_build/`**: at most one year's CSV (≤ 2 GB) plus the small finished yearly files. The folder
    is **deleted when the build finishes**. If the build fails or is interrupted, re-running the notebook resumes
    from the last finished year. (If the process is killed outright, a half-downloaded CSV can be left in that
    folder; the next run overwrites it, and the folder is deleted once the build completes.)

    How the bulk file is read: a zip has its table of contents at the end, so with HTTP "range" requests
    (`_RangeFile`) we can list its files and download just the ones we want. The API's download links expire
    after ~30 seconds, so a fresh one is requested whenever the current one is getting old.

    **To keep more EPC columns** (energy rating, heating costs, …), add them to `condense_csv` and to
    `EPC_COLUMNS` (in the setup block) and bump `EPC_LOOKUP_VERSION`. A lookup missing any column in `EPC_COLUMNS`
    is rebuilt automatically on the next run (the old one is kept until the new one is ready); without a token the
    older lookup still works for sold homes.

    The token setup, which the *Load the data* box also shows when the lookup is missing:
    """)
    return


@app.cell(hide_code=True)
def _():
    TOKEN_HELP = mo.md(r"""
    1. Sign in (free GOV.UK One Login) at
       [get-energy-performance-data.communities.gov.uk](https://get-energy-performance-data.communities.gov.uk/)
       and copy the **bearer token** from your *my account* page.
    2. Create a file called **`.env`** next to this notebook (in the project folder) containing one line:

       ```
       EPC_API_TOKEN=paste-your-token-here
       ```
    3. Reload the notebook. The one-off build then runs (a few minutes).

    The `.env` file is git-ignored and the notebook never prints the token. **Use your own token** (don't share
    one between people), and don't paste it into the notebook, chat or an email. It is only needed for the build;
    afterwards the lookup is all you need. Without it the notebook still works, using postcode-level locations only.

    A note on use: the EPC licence only allows its *address* data to be used for energy-efficiency-related purposes
    or non-commercial research and study (UPRNs and other fields are open). Keep this analysis internal unless
    you've checked the [licensing terms](https://get-energy-performance-data.communities.gov.uk/guidance/licensing-restrictions).
    """)
    TOKEN_HELP
    return (TOKEN_HELP,)


@app.cell(hide_code=True)
def _():
    class EPCAuthError(Exception):
        """The EPC API rejected our bearer token."""


    class _RangeFile(io.RawIOBase):
        """A read-only, seekable view of a remote file, using HTTP range requests.

        The API's download links are only valid for ~30 seconds, so `get_url` is called again
        whenever the current link is getting old (or Amazon says it has expired)."""

        def __init__(self, get_url):
            self.get_url, self._url, self._issued, self.pos = get_url, None, 0.0, 0
            r = self._get({"Range": "bytes=0-0"})
            self.size = int(r.headers["content-range"].split("/")[1])

        def _fresh_url(self, force=False):
            if force or self._url is None or time.time() - self._issued > 15:
                self._url, self._issued = self.get_url(), time.time()
            return self._url

        def _get(self, headers):
            for attempt in range(5):
                try:
                    r = httpx.get(self._fresh_url(force=attempt > 0), headers=headers, timeout=300)
                    if r.status_code in (200, 206):
                        return r
                    if r.status_code != 403:  # 403 = link expired: loop round for a fresh one
                        r.raise_for_status()
                except httpx.TransportError:
                    pass
                time.sleep(min(2 ** attempt, 10))
            raise RuntimeError("Could not download from the EPC bulk file; try again later.")

        def seekable(self):
            return True

        def readable(self):
            return True

        def tell(self):
            return self.pos

        def seek(self, offset, whence=0):
            self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
            return self.pos

        def readinto(self, b):
            n = min(len(b), self.size - self.pos)
            if n <= 0:
                return 0
            r = self._get({"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
            b[:len(r.content)] = r.content
            self.pos += len(r.content)
            return len(r.content)


    def _remote_zip(token):
        """Ask the API for the bulk file; returns a ZipFile that reads it remotely."""

        def get_url():
            r = httpx.get(
                EPC_API_BASE + "/api/files/domestic/csv", timeout=60, follow_redirects=False,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )
            if r.status_code in (401, 403):
                raise EPCAuthError(f"HTTP {r.status_code}")
            if r.status_code not in (301, 302, 303, 307, 308) or "location" not in r.headers:
                raise RuntimeError(f"Unexpected response from the EPC API (HTTP {r.status_code}).")
            # (the link goes to Amazon S3; we deliberately don't send our token there)
            return r.headers["location"]

        return zipfile.ZipFile(io.BufferedReader(_RangeFile(get_url), buffer_size=16 << 20))


    def epc_certificate_members(token):
        """(name, uncompressed size) of each certificates file inside the remote bulk zip."""
        with _remote_zip(token) as z:
            return [(i.filename, i.file_size) for i in z.infolist()
                    if i.filename.lower().startswith("certificates") and i.filename.lower().endswith(".csv")]


    def fetch_epc_member(token, name, dest):
        """Download and unpack one file from the remote bulk zip into `dest`."""
        with _remote_zip(token) as z, z.open(name) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)


    def condense_csv(csv_path, part_path):
        """One year of certificates -> Parquet with just the columns we keep (EPC_COLUMNS): one row per
        certificate, so each sale can use the certificate from its own time and each home keeps its history."""
        duckdb.connect().execute(
            f"""
            COPY (
                SELECT DISTINCT {", ".join(EPC_COLUMNS)}
                FROM (
                    SELECT upper(trim(coalesce(postcode, '')))  AS postcode,
                           trim(coalesce(address1, ''))         AS address1,
                           trim(coalesce(address2, ''))         AS address2,
                           trim(coalesce(address3, ''))         AS address3,
                           TRY_CAST(uprn AS BIGINT)             AS uprn,
                           CASE WHEN TRY_CAST(total_floor_area AS DOUBLE) > 0
                                THEN TRY_CAST(total_floor_area AS DOUBLE) END AS floor_area,
                           TRY_CAST(lodgement_date AS DATE)     AS lodged,
                           nullif(trim(local_authority), '')    AS la_code,
                           -- tenure and why the certificate was made, as written (lower case): classified
                           -- when read (epc_tenure macro), so the rules can change without a rebuild
                           nullif(lower(trim(tenure)), '')      AS tenure_raw,
                           nullif(lower(trim(transaction_type)), '') AS reason_raw,
                           nullif(trim(property_type), '')      AS property_type,
                           CASE WHEN lower(trim(built_form)) IN ('', 'not recorded', 'no data!') THEN NULL
                                ELSE trim(built_form) END       AS built_form,
                           CASE WHEN regexp_matches(
                                   regexp_replace(trim(construction_age_band), '^England and Wales: ', ''),
                                   '^(before|[12][0-9]{{3}})')
                                THEN regexp_replace(trim(construction_age_band), '^England and Wales: ', '')
                           END                                  AS age_band,
                           nullif(lower(trim(floor_level)), '') AS floor_level,
                           round(TRY_CAST(number_habitable_rooms AS DOUBLE))::INTEGER AS rooms,
                           round(TRY_CAST(number_heated_rooms AS DOUBLE))::INTEGER    AS heated_rooms
                    FROM read_csv('{csv_path}', all_varchar = true, ignore_errors = true,
                                  quote = '"', escape = '"')
                )
                WHERE uprn IS NOT NULL AND postcode <> ''
            ) TO '{part_path}' (FORMAT parquet, COMPRESSION zstd)
            """
        )


    def read_epc_token():
        """The EPC API token from .env (or an environment variable), or "" if there isn't one. Never displayed."""
        return (
            (dotenv_values(ENV_FILE).get("EPC_API_TOKEN") if ENV_FILE.exists() else None)
            or os.environ.get("EPC_API_TOKEN")
            or ""
        ).strip()


    def build_epc_lookup(token, dest=EPC_LOOKUP):
        """The one-off build of the EPC lookup (see above) into `dest`. Returns None on success, else a message
        saying what went wrong."""
        parts = EPC_WORK / f"parts_v{EPC_LOOKUP_VERSION}"  # versioned, so old-format parts are never reused
        try:
            names = [n for n, _ in epc_certificate_members(token)]
            parts.mkdir(parents=True, exist_ok=True)  # only create temp files once we know we can start
            with mo.status.progress_bar(total=len(names), title="Building the EPC lookup (one-off)") as bar:
                for name in names:
                    part = parts / (name.replace(".csv", "") + ".parquet")
                    if not part.exists():  # resumable: skip finished years
                        csv = EPC_WORK / name
                        tmp_part = part.with_suffix(".part")
                        try:
                            for attempt in range(3):
                                try:
                                    fetch_epc_member(token, name, csv)
                                    break
                                except EPCAuthError:
                                    raise
                                except Exception:
                                    if attempt == 2:
                                        raise
                            condense_csv(csv, tmp_part)
                            tmp_part.replace(part)
                        finally:  # never leave half-finished files behind
                            csv.unlink(missing_ok=True)
                            tmp_part.unlink(missing_ok=True)
                    bar.update(subtitle=name)
            # Merge the yearly files: one row per certificate, sorted by postcode so that reading a few
            # postcodes' certificates only touches part of the file.
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".parquet.part")
            duckdb.connect().execute(
                f"""
                COPY (
                    SELECT DISTINCT {", ".join(EPC_COLUMNS)}
                    FROM read_parquet('{parts}/*.parquet')
                    ORDER BY postcode, uprn, lodged
                ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
                """
            )
            tmp.replace(dest)
            shutil.rmtree(EPC_WORK, ignore_errors=True)  # delete all the temporary files
            try:
                EPC_WORK.parent.rmdir()  # and data/tmp itself if now empty
            except OSError:
                pass
            return None
        except EPCAuthError:
            return ("⚠️ The EPC API **rejected the token**: check `EPC_API_TOKEN` in your `.env` file (tokens can "
                    "expire; copy a fresh one from your *my account* page). Locations are postcode-level for now.")
        except Exception as e:
            return (f"⚠️ The EPC lookup build stopped: `{type(e).__name__}: {e}`. Reload the notebook to resume "
                    "from the last finished year. Locations are postcode-level for now.")

    return build_epc_lookup, read_epc_token


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## OS lookups

    - `ensure_os_uprn`: the **OS Open UPRN** download (~620 MB zip, free, no login; checksum-verified). Its
      2.3 GB CSV is converted once into a Parquet file holding just the UPRN and its coordinates (British National
      Grid metres, which the spreading step works in). The big CSV is deleted afterwards.
    - `load_postcodes`: **Code-Point Open** (~15 MB zip) gives a British National Grid easting/northing for every
      postcode in Great Britain, and the ONS code of the local authority it is in today (`la_code`, which the
      price adjustment uses). It is read straight out of its zip. Postcodes with positional quality `90` (no
      coordinate) are dropped, and postcodes are compared without spaces (`pc_key`).
    - `prepare_lookups` runs everything the *Load the data* step needs that doesn't depend on the years:
      Code-Point Open, the EPC lookup (building it if there's a token and no lookup yet) and OS Open UPRN. It
      returns the Code-Point zip, whether exact locations are available, and a one-line status.
    """)
    return


@app.cell(hide_code=True)
def _(build_epc_lookup, fetch_os_product, read_epc_token):
    def ensure_os_uprn():
        """OS_UPRN_PARQUET (uprn, easting, northing), downloading and converting it the first time."""
        if not OS_UPRN_PARQUET.exists():
            zip_path = fetch_os_product(OS_UPRN_META_URL, OS_UPRN_FILE_URL,
                                        OS_UPRN_DIR / "osopenuprn.zip", "OS Open UPRN")
            with mo.status.spinner(title="Converting OS Open UPRN to Parquet (one-off)…"):
                extract = OS_UPRN_DIR / "extracted"
                with zipfile.ZipFile(zip_path) as z:
                    name = next(n for n in z.namelist() if n.endswith(".csv"))
                    z.extract(name, extract)
                csv = extract / name
                OS_UPRN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
                tmp = OS_UPRN_PARQUET.with_suffix(".parquet.part")
                duckdb.connect().execute(
                    f"""
                    COPY (
                        SELECT UPRN::BIGINT AS uprn, X_COORDINATE::DOUBLE AS easting,
                               Y_COORDINATE::DOUBLE AS northing
                        FROM read_csv('{csv}')
                    ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
                    """
                )
                tmp.replace(OS_UPRN_PARQUET)
                csv.unlink()  # the 2.3 GB CSV is no longer needed
        return OS_UPRN_PARQUET


    def epc_lookup_current():
        """True if the EPC lookup has every column in EPC_COLUMNS (older builds kept fewer)."""
        have = {r[0] for r in duckdb.connect().sql(f"DESCRIBE SELECT * FROM '{EPC_LOOKUP}'").fetchall()}
        return set(EPC_COLUMNS) <= have


    def load_postcodes(codepoint_zip):
        """Code-Point Open as a table: pc_key (postcode without spaces), easting, northing, la_code (the
        postcode's current local authority, as an ONS code)."""
        cols = ["pc", "pq", "easting", "northing", "cy", "rh", "lh", "cc", "dc", "wc"]  # we need pc, pq, easting, northing, dc
        frames = []
        with zipfile.ZipFile(codepoint_zip) as z:
            for name in z.namelist():
                if name.startswith("Data/CSV/") and name.endswith(".csv"):
                    frames.append(
                        pl.read_csv(
                            io.BytesIO(z.read(name)), has_header=False, new_columns=cols,
                            schema_overrides={"pc": pl.String, "pq": pl.Int32, "easting": pl.Float64,
                                              "northing": pl.Float64, "dc": pl.String},
                        ).select("pc", "pq", "easting", "northing", "dc")
                    )
        return (
            pl.concat(frames)
            .filter(pl.col("pq") != 90)
            .with_columns(pc_key=pl.col("pc").str.replace_all(" ", "").str.to_uppercase())
            .select("pc_key", "easting", "northing", la_code="dc")
            .unique("pc_key")
        )


    def prepare_lookups():
        """Everything the location steps need, built if missing: {"codepoint", "exact", "message"}."""
        codepoint = fetch_os_product(CODEPOINT_META_URL, CODEPOINT_FILE_URL,
                                     CODEPOINT_DIR / "codepo_gb.zip", "Code-Point Open")
        problem = None
        if not EPC_LOOKUP.exists() or not epc_lookup_current():
            token = read_epc_token()
            if token:
                problem = build_epc_lookup(token)
            elif EPC_LOOKUP.exists():
                problem = ("The EPC lookup is an **older version** without tenure, property type etc., and there is "
                           "no API token to rebuild it, so only sold homes can be shown.")
            else:
                problem = "No EPC lookup yet, and no API token to build it with, so **every pin will be postcode-level**."
        ensure_os_uprn()
        epc_ready = EPC_LOOKUP.exists()
        homes_ready = epc_ready and epc_lookup_current()
        if epc_ready:
            n, u = duckdb.connect().sql(
                f"SELECT count(*), count(DISTINCT uprn) FROM '{EPC_LOOKUP}'").fetchall()[0]
            message = (f"Exact locations ready: EPC lookup of {n:,} addresses covering {u:,} properties "
                       f"({EPC_LOOKUP.stat().st_size / 1e6:,.0f} MB), and OS Open UPRN.")
        else:
            message = problem or "No EPC lookup available, so every pin will be postcode-level."
        if problem and epc_ready:
            message += " " + problem
        return {"codepoint": codepoint, "exact": epc_ready and OS_UPRN_PARQUET.exists(),
                "homes": homes_ready and OS_UPRN_PARQUET.exists(), "message": message}

    return load_postcodes, prepare_lookups


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Loading the sales

    `load_sales` makes a DuckDB view, `ppd`, over the Price Paid CSVs. The files have **no header row**, so we
    name the columns ourselves (the order comes from HMLR's published guidance). [DuckDB](https://duckdb.org) reads
    the CSVs directly and does the heavy filtering and grouping quickly, without loading millions of rows into
    Python.

    | Column | Meaning |
    |---|---|
    | `price` | sale price in £ from the transfer deed |
    | `date` | completion date of the sale |
    | `postcode` | postcode **at the time of the sale** (`pc_key` is the same without spaces) |
    | `ptype` | `D` detached, `S` semi-detached, `T` terraced (incl. end-terrace), `F` flat/maisonette, `O` other |
    | `new_build` | `Y` newly built, `N` established |
    | `tenure` | `F` freehold, `L` leasehold |
    | `paon`, `saon`, `street` | house number/name, flat/unit within the building, street |
    | `category` | `A` = standard market sale; `B` = additional (repossessions, buy-to-lets bought with a mortgage, transfers to companies, "other" property types) |
    | `status` | `A` added, `C` changed, `D` deleted (deleted rows are dropped) |

    Sales without a postcode are dropped. One data-quality fix while loading: about 0.3% of rows are exact
    duplicates (same address, date and price under different transaction IDs), so we keep one of each.
    """)
    return


@app.function(hide_code=True)
def load_sales(ppd_files):
    """A DuckDB connection with a `ppd_nominal` view over the given Price Paid CSVs (`adjust_prices` then
    builds `ppd` from it)."""
    con = duckdb.connect()
    # DuckDB can't take bind parameters in CREATE VIEW, so write the (local) file list in as a literal.
    files = ", ".join("'" + str(p).replace("'", "''") + "'" for p in ppd_files)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW ppd_nominal AS
        SELECT
            tid, price, CAST(date AS DATE) AS date,
            replace(upper(coalesce(postcode, '')), ' ', '') AS pc_key,
            upper(coalesce(postcode, '')) AS postcode,
            ptype, new_build, tenure,
            upper(trim(coalesce(paon, '')))   AS paon,
            upper(trim(coalesce(saon, '')))   AS saon,
            upper(trim(coalesce(street, ''))) AS street,
            upper(trim(coalesce(town, '')))   AS town,
            upper(trim(coalesce(district, ''))) AS district,
            upper(trim(coalesce(county, '')))   AS county,
            category
        FROM read_csv(
            [{files}], header = false, quote = '"',
            columns = {{
                'tid': 'VARCHAR', 'price': 'BIGINT', 'date': 'TIMESTAMP',
                'postcode': 'VARCHAR', 'ptype': 'VARCHAR', 'new_build': 'VARCHAR',
                'tenure': 'VARCHAR', 'paon': 'VARCHAR', 'saon': 'VARCHAR',
                'street': 'VARCHAR', 'locality': 'VARCHAR', 'town': 'VARCHAR',
                'district': 'VARCHAR', 'county': 'VARCHAR', 'category': 'VARCHAR',
                'status': 'VARCHAR'
            }}
        )
        WHERE status <> 'D' AND postcode IS NOT NULL AND postcode <> ''
        -- ~0.3% of rows are exact repeats (same address, date and price, different
        -- transaction id); keep just one of each.
        QUALIFY row_number() OVER (
            PARTITION BY postcode, paon, saon, street, date, price ORDER BY tid
        ) = 1
        """
    )
    return con


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Adjusting prices to today (UK HPI)

    A sale from 2015 and one from 2025 aren't comparable at face value, so every sale also gets an **adjusted
    price**: what it would sell for in the **reference month**, the latest month of the UK House Price Index
    (about two months behind today, because the index waits for sales to be registered).

    $$\text{adjusted price} = \text{price} \times
    \frac{\text{HPI}(\text{area}, \text{type}, \text{reference month})}{\text{HPI}(\text{area}, \text{type}, \text{sale month})}$$

    - **Index.** The [UK House Price Index](https://www.gov.uk/government/collections/uk-house-price-index-reports)
      (HM Land Registry with ONS) is built from these same Price Paid sales, as a mix-adjusted (hedonic) index, so it
      tracks the price of a like-for-like home rather than the average of whatever happened to sell. It has a series
      per **local authority** and per **property type** (detached, semi, terraced, flat), monthly since January
      1995.
    - **Area.** The sale's local authority *as it is today*, found from its postcode (`la_code` in Code-Point Open),
      because the HPI only publishes today's local authorities: the `district` written on older sales often names
      a council that has since merged (Taunton Deane, Aylesbury Vale, …). If the postcode isn't in Code-Point Open
      (retired postcodes, about 0.3% of sales), the district name is used when it still matches a local authority;
      failing that (and for the Isles of Scilly, which has no series of its own) the England & Wales series.
      `hpi_match` records how the area was found: `postcode`, `district` or `national`.
    - **Type.** The series for the sale's property type. Where there isn't one, the area's all-properties series:
      always for `O` (other), which the HPI doesn't break out, and for the City of London's few houses (it has
      no detached or semi series, and no terraced one before Oct 2015).
    - **Which series was used** is recorded in `hpi_series`: `LA · type` (the sale's own local authority and
      property type, the precise case), `LA · all types`, `E&W · type` or `E&W · all types`. The *Load the data*
      box shows the split for everything loaded, and §1 warns when under 99% of its pins are `LA · type`.
    - **Month.** The calendar month of the sale. Sales after the reference month (registered before the index
      caught up) are already at current prices, so they keep their price (factor 1).

    `load_hpi` loads the index (England & Wales areas only) into a DuckDB table `hpi` and returns the reference
    month. `adjust_prices` then defines the `ppd` view everything else reads: the sales from `ppd_nominal` plus
    `hpi_area`, `hpi_match`, `hpi_series`, `hpi_factor` and `adj_price`. Because `ppd` is a view, the adjustment costs nothing
    until a query reads it, and only for the rows it reads.

    The HPI revises its latest few months as late sales are registered, so a refreshed file can move recent
    adjusted prices by a percent or so.
    """)
    return


@app.function(hide_code=True)
def load_hpi(con, hpi_csv):
    """Load the UK HPI full file into DuckDB table `hpi`, one row per area and month: area_code, area_name
    (upper case), month, and the index for all properties (i_all) and each type (i_d, i_s, i_t, i_f).

    Keeps England & Wales local authorities and the England & Wales series. Returns the reference month."""
    path = str(hpi_csv).replace("'", "''")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE hpi AS
        SELECT AreaCode AS area_code, upper(RegionName) AS area_name, Date AS month,
               "Index" AS i_all, DetachedIndex AS i_d, SemiDetachedIndex AS i_s,
               TerracedIndex AS i_t, FlatIndex AS i_f
        FROM read_csv('{path}', header = true, dateformat = '%d/%m/%Y',
                      types = {{'Date': 'DATE', 'Index': 'DOUBLE', 'DetachedIndex': 'DOUBLE',
                               'SemiDetachedIndex': 'DOUBLE', 'TerracedIndex': 'DOUBLE', 'FlatIndex': 'DOUBLE'}})
        WHERE (regexp_full_match(AreaCode, '(E0[6-9]|W06)\\d{{6}}') OR AreaCode = '{HPI_EW}')
          AND "Index" IS NOT NULL
        """
    )
    return con.sql(f"SELECT max(month) FROM hpi WHERE area_code = '{HPI_EW}'").fetchall()[0][0]


@app.function(hide_code=True)
def hpi_coverage(counts):
    """One sentence on which HPI series prices were adjusted with, from {hpi_series: count}: the share on
    their own local authority and property type, then each fallback that was needed."""
    total = max(sum(counts.values()), 1)

    def pct(n):
        return "<0.1%" if 0 < n / total < 0.001 else f"{n / total:.1%}"

    fallbacks = {
        "LA · all types": "their local authority's all-types series (property type O, which the HPI doesn't "
                          "break out, or a type with no series in that area)",
        "E&W · type": "the England & Wales series for their type (area has no series of its own)",
        "E&W · all types": "the England & Wales all-types series",
    }
    parts = [f"{pct(counts[k])} {v}" for k, v in fallbacks.items() if counts.get(k)]
    text = f"{pct(counts.get('LA · type', 0))} used their own local authority and property type"
    return text + ("; " + ", ".join(parts) + "." if parts else ".")


@app.function(hide_code=True)
def adjust_prices(con, postcodes, ref_month):
    """Define the `ppd` view: `ppd_nominal` plus each sale's HPI area, how it was found, the adjustment
    factor and the price adjusted to `ref_month` (run `load_sales` and `load_hpi` first)."""
    con.register("_postcodes", postcodes.select("pc_key", "la_code").to_arrow())
    con.execute("CREATE OR REPLACE TABLE pc_la AS SELECT pc_key, la_code FROM _postcodes")
    con.unregister("_postcodes")
    con.execute(f"""
        CREATE OR REPLACE TABLE hpi_areas AS
        SELECT DISTINCT area_code, area_name FROM hpi WHERE area_code <> '{HPI_EW}'
    """)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW ppd AS
        WITH s AS (
            SELECT p.*,
                   coalesce(a1.area_code, a2.area_code, '{HPI_EW}') AS hpi_area,
                   CASE WHEN a1.area_code IS NOT NULL THEN 'postcode'
                        WHEN a2.area_code IS NOT NULL THEN 'district'
                        ELSE 'national' END AS hpi_match,
                   -- the sale's month, or the reference month for sales after it (factor 1)
                   least(date_trunc('month', p.date)::DATE, DATE '{ref_month}') AS hpi_month
            FROM ppd_nominal p
            LEFT JOIN pc_la c ON c.pc_key = p.pc_key
            LEFT JOIN hpi_areas a1 ON a1.area_code = c.la_code
            LEFT JOIN hpi_areas a2 ON a2.area_name = p.district
        ),
        f AS (
            SELECT s.*,
                   -- the property type's own series (NULL where there isn't one for this area and month)
                   CASE s.ptype WHEN 'D' THEN r.i_d / h.i_d WHEN 'S' THEN r.i_s / h.i_s
                                WHEN 'T' THEN r.i_t / h.i_t WHEN 'F' THEN r.i_f / h.i_f END AS type_factor,
                   r.i_all / h.i_all AS all_factor
            FROM s
            LEFT JOIN hpi h ON h.area_code = s.hpi_area AND h.month = s.hpi_month
            LEFT JOIN hpi r ON r.area_code = s.hpi_area AND r.month = DATE '{ref_month}'
        )
        SELECT * EXCLUDE (hpi_month, type_factor, all_factor),
               -- which series was used: the area (local authority or England & Wales) and the type (own or all)
               CASE WHEN hpi_area = '{HPI_EW}' THEN 'E&W' ELSE 'LA' END || ' · '
                   || CASE WHEN type_factor IS NOT NULL THEN 'type' ELSE 'all types' END AS hpi_series,
               coalesce(type_factor, all_factor) AS hpi_factor,
               round(price * coalesce(type_factor, all_factor))::BIGINT AS adj_price
        FROM f
        """
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Address matching

    `selection_filter` turns §1's controls (local authority, property types, category B) into a SQL filter on
    `ppd`, which the matching and grouping steps share. The local authority is the one the sale's postcode is in
    today (`hpi_area`, see *Adjusting prices to today*), not the `district` written on the sale, so that sales and
    EPC homes are selected the same way and merged councils (Taunton Deane, Aylesbury Vale, …) come under the
    council that replaced them.

    `match_uprns` gives every *distinct sale address* in the selection a **UPRN**, before sales are grouped into
    properties. The UPRN does two jobs: it gives the property's **exact coordinate**, and it is a much better way
    to recognise "the same property" across several sales than the address text, which can be written differently
    each time (`FLAT 1` vs `1`, `12A` vs `12 A`).

    A sale address is matched to an EPC certificate address in the **same postcode**. The two datasets write
    addresses differently (`FLAT 4, GUTHRIE COURT` vs `4 Guthrie Court`, `Rd` vs `Road`…), so both are
    **normalised** the same way first (the `norm_addr` macro):

    1. upper-case, punctuation → spaces;
    2. drop filler words (`FLAT`, `APARTMENT`, `UNIT`, `ROOM`, `THE`, …);
    3. glue house-number letters (`12 A` → `12A`), expand `RD` → `ROAD`;
    4. split into words, remove repeats and **sort them**, so word order doesn't matter.

    Then we look for an exact match, trying three progressively looser readings of the EPC address (the "tiers":
    all three lines → first two lines → first line only; EPC records often put the street in a different line or
    add a village name). A match is accepted only if it points to **exactly one** UPRN: if several different
    properties in the postcode fit equally well, the address is left unmatched rather than guessed.

    The result is three temporary tables in DuckDB, which `properties` reads:

    - `addr_match(pc_key, paon, saon, street, uprn, match_tier)`: one row per matched sale address;
    - `uprn_info(uprn, match_tier, easting, northing)`: one row per matched property, with its OS Open UPRN
      coordinate;
    - `addr_certs(pc_key, paon, saon, street, lodged, floor_area)`: the certificates behind each match, with
      their dates and floor areas, so `properties` can take the floor area from around the time of each sale.
      Only the certificates **whose address matched** are kept, not every certificate on the UPRN: a UPRN
      sometimes covers a house *and* its annex (or a building split into flats), each with its own certificate,
      and taking any certificate on the UPRN could give a house the annex's 29 m². Floor areas outside 15 to
      1,000 m² are left out (almost always typing errors), and certificates for the same address lodged the same
      day are combined (median).

    Only UPRNs that OS Open UPRN can place are kept. With exact locations off, all three tables are left empty.
    How reliable this is: see *How accurate are the pins?* in §1.
    """)
    return


@app.cell(hide_code=True)
def _():
    def selection_filter(area_code, ptypes, include_b):
        """SQL WHERE clause on `ppd` for §1's selection. `area_code` is a local authority's ONS code (matched
        against the sale's `hpi_area`: its postcode's current local authority) or ALL_EW."""
        types = ", ".join(f"'{t}'" for t in (ptypes or ["D", "S", "T", "F"]))
        where = [f"ptype IN ({types})"]
        if area_code != ALL_EW:
            where.append("hpi_area = '" + area_code.replace("'", "''") + "'")
        if not include_b:
            where.append("category = 'A'")
        return " AND ".join(where)


    def match_uprns(con, where, exact):
        """Fill the addr_match, uprn_info and addr_certs tables (see above) for the sales matching `where`.

        Returns {"exact", "n_addr" (distinct sale addresses), "n_matched", "tiers" ({tier: count})}."""
        n_addr = con.sql(
            f"SELECT count(*) FROM (SELECT DISTINCT pc_key, paon, saon, street FROM ppd WHERE {where})"
        ).fetchall()[0][0]
        con.execute("""CREATE OR REPLACE TEMP TABLE addr_match (
            pc_key VARCHAR, paon VARCHAR, saon VARCHAR, street VARCHAR, uprn BIGINT, match_tier INTEGER)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE uprn_info (
            uprn BIGINT, match_tier INTEGER, easting DOUBLE, northing DOUBLE)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE addr_certs (
            pc_key VARCHAR, paon VARCHAR, saon VARCHAR, street VARCHAR, lodged DATE, floor_area DOUBLE)""")
        tiers = {}
        if exact:
            # The address normaliser (steps 1-4 above).
            con.execute(r"""
                CREATE OR REPLACE MACRO norm_addr(s) AS (
                  list_aggr(list_sort(list_distinct(string_split(trim(regexp_replace(
                    regexp_replace(
                      regexp_replace(
                        regexp_replace(
                          regexp_replace(upper(coalesce(s, '')), '[^A-Z0-9 ]', ' ', 'g'),
                          '\b(FLAT|APARTMENT|APT|UNIT|ROOM|STUDIO|MAISONETTE|THE)\b', ' ', 'g'),
                        '\b(\d+) ([A-Z])\b', '\1\2', 'g'),
                      '\bRD\b', 'ROAD', 'g'),
                    ' +', ' ', 'g')), ' '))), 'string_agg', ' ')
                )
            """)
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE drawn_keys AS
                SELECT DISTINCT pc_key, paon, saon, street,
                       norm_addr(saon || ' ' || paon || ' ' || street) AS k
                FROM ppd WHERE {where}
            """)
            # EPC certificates, only for the postcodes we need, with their addresses in three "readings" (tiers).
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE epc_rows AS
                WITH e AS (
                    SELECT replace(postcode, ' ', '') AS pc, uprn, address1, address2, address3,
                           floor_area, lodged
                    FROM read_parquet('{EPC_LOOKUP}')
                    WHERE replace(postcode, ' ', '') IN (SELECT pc_key FROM drawn_keys)
                )
                SELECT * FROM (
                    SELECT pc, uprn, norm_addr(address1 || ' ' || address2 || ' ' || address3) AS k, 1 AS tier,
                           floor_area, lodged FROM e
                    UNION ALL SELECT pc, uprn, norm_addr(address1 || ' ' || address2), 2, floor_area, lodged FROM e
                    UNION ALL SELECT pc, uprn, norm_addr(address1), 3, floor_area, lodged FROM e
                ) WHERE k <> ''
            """)
            con.execute("CREATE OR REPLACE TEMP TABLE epc_keys AS SELECT DISTINCT pc, k, uprn, tier FROM epc_rows")
            # For each address: the strictest tier with any candidate; accept if exactly one UPRN.
            con.execute("""
                CREATE OR REPLACE TEMP TABLE best AS
                SELECT pc_key, paon, saon, street, tier AS match_tier, uprn FROM (
                    SELECT d.pc_key, d.paon, d.saon, d.street, e.tier,
                           count(DISTINCT e.uprn) AS n_uprn, min(e.uprn) AS uprn,
                           row_number() OVER (PARTITION BY d.pc_key, d.paon, d.saon, d.street
                                              ORDER BY e.tier) AS r
                    FROM drawn_keys d JOIN epc_keys e ON d.pc_key = e.pc AND d.k = e.k
                    GROUP BY d.pc_key, d.paon, d.saon, d.street, e.tier
                ) WHERE r = 1 AND n_uprn = 1
            """)
            # Coordinates (OS Open UPRN) for each matched UPRN.
            con.execute(f"""
                INSERT INTO uprn_info
                SELECT b.uprn, min(b.match_tier)::INTEGER, any_value(u.easting), any_value(u.northing)
                FROM best b
                JOIN read_parquet('{OS_UPRN_PARQUET}') u ON u.uprn = b.uprn
                GROUP BY b.uprn
            """)
            con.execute("""
                INSERT INTO addr_match
                SELECT pc_key, paon, saon, street, uprn, match_tier::INTEGER FROM best
                WHERE uprn IN (SELECT uprn FROM uprn_info)
            """)
            # The certificates behind each match: same UPRN, and an address that matched at the same tier.
            con.execute("""
                INSERT INTO addr_certs
                SELECT a.pc_key, a.paon, a.saon, a.street, r.lodged, median(r.floor_area)
                FROM addr_match a
                JOIN drawn_keys d USING (pc_key, paon, saon, street)
                JOIN epc_rows r ON r.pc = a.pc_key AND r.k = d.k AND r.tier = a.match_tier AND r.uprn = a.uprn
                WHERE r.floor_area BETWEEN 15 AND 1000 AND r.lodged IS NOT NULL
                GROUP BY ALL
            """)
            tiers = dict(con.sql(
                "SELECT match_tier, count(*) FROM addr_match GROUP BY 1 ORDER BY 1"
            ).fetchall())
        return {"exact": exact, "n_addr": n_addr, "n_matched": sum(tiers.values()), "tiers": tiers}

    return match_uprns, selection_filter


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## One row per property

    `properties` groups the selected sales into properties, one row each, keeping:

    - the **latest** sale price and date (what the pin shows), and that price adjusted to the reference month
      (`latest_adj_price`, with `hpi_match` and `hpi_series` saying how its index was chosen);
    - the number of sales since 2008;
    - a short **sale history** string with each adjusted price in brackets, e.g.
      `2019: £250,000 [£318,000] → 2024: £310,000 [£322,000]`;
    - the UPRN and its coordinate from `uprn_info`, where it was matched;
    - the **floor area at the time of the latest sale** (`floor_area`) and the date of the certificate it came
      from (`floor_area_epc_date`). Since 2008 a home needs an EPC before it is marketed, so the certificate
      that applied to a sale is normally the latest one lodged on or before it. We use that one if it was still
      valid (EPCs last 10 years). If there isn't one, or it had expired, we use the first certificate lodged
      after the sale (older sales, new builds), and only failing that the expired one. Taking each sale's own
      certificate matters for older sales: for sales in 2012 the property's *latest* certificate was lodged
      after the sale in about 6 cases in 10, often after an extension or a later let;
    - **price per m²** of floor area, for the latest sale as paid (`price_m2`) and adjusted (`adj_price_m2`),
      wherever there is a floor area (15 to 1,000 m², see `addr_certs` above).

    **What counts as "the same property"?** Its **UPRN** where `match_uprns` found one, so `FLAT 1, 12 HIGH ST`
    and `1, 12 HIGH ST` are recognised as one flat. Where there is no UPRN it falls back to the exact address text
    (postcode + house number/name + flat + street).

    Housekeeping: if grouping makes two sales identical (same property, same date, same price) only one is kept;
    and the displayed address, type etc. come from the **most recent** sale.
    """)
    return


@app.function(hide_code=True)
def properties(con, where):
    """One row per property for the sales matching `where` (run `match_uprns` with the same `where` first)."""
    return pl.from_arrow(con.sql(
        f"""
        WITH s AS (
            SELECT p.*, a.uprn,
                   CASE WHEN a.uprn IS NOT NULL THEN 'U' || a.uprn
                        ELSE 'A|' || p.pc_key || '|' || p.saon || '|' || p.paon || '|' || p.street
                   END AS prop_key
            FROM ppd p
            LEFT JOIN addr_match a
                   ON a.pc_key = p.pc_key AND a.paon = p.paon AND a.saon = p.saon AND a.street = p.street
            WHERE {where}
            QUALIFY row_number() OVER (
                PARTITION BY prop_key, p.date, p.price ORDER BY p.tid
            ) = 1
        ),
        -- Each sale's floor area: from the latest certificate lodged on or before the sale, if it was still
        -- valid (EPCs last 10 years); otherwise the first one lodged after the sale; failing that, the old one.
        sf AS (
            SELECT s.*,
                   CASE WHEN cb.lodged >= s.date - INTERVAL 10 YEAR OR ca.lodged IS NULL
                        THEN cb.floor_area ELSE ca.floor_area END AS sale_floor_area,
                   CASE WHEN cb.lodged >= s.date - INTERVAL 10 YEAR OR ca.lodged IS NULL
                        THEN cb.lodged ELSE ca.lodged END AS sale_epc_date
            FROM s
            ASOF LEFT JOIN addr_certs cb
                ON cb.pc_key = s.pc_key AND cb.paon = s.paon AND cb.saon = s.saon AND cb.street = s.street
               AND cb.lodged <= s.date
            ASOF LEFT JOIN addr_certs ca
                ON ca.pc_key = s.pc_key AND ca.paon = s.paon AND ca.saon = s.saon AND ca.street = s.street
               AND ca.lodged >= s.date
        ),
        g AS (
            SELECT prop_key,
                   any_value(uprn)              AS uprn,
                   arg_max(postcode, date)      AS postcode,
                   arg_max(pc_key, date)        AS pc_key,
                   arg_max(paon, date)          AS paon,
                   arg_max(saon, date)          AS saon,
                   arg_max(street, date)        AS street,
                   arg_max(town, date)          AS town,
                   arg_max(district, date)      AS district,
                   arg_max(ptype, date)         AS ptype,
                   arg_max(tenure, date)        AS tenure,
                   arg_max(new_build, date)     AS new_build,
                   arg_max(price, date)         AS latest_price,
                   arg_max(adj_price, date)     AS latest_adj_price,
                   arg_max(sale_floor_area, date) AS floor_area,      -- for the latest sale (see sf)
                   arg_max(sale_epc_date, date) AS floor_area_epc_date,
                   arg_max(hpi_match, date)     AS hpi_match,
                   arg_max(hpi_series, date)    AS hpi_series,
                   max(date)                    AS latest_date,
                   count(*)                     AS n_sales,
                   string_agg(
                       strftime(date, '%Y') || ': £' || format('{{:,}}', price)
                       || coalesce(' [£' || format('{{:,}}', adj_price) || ']', ''),
                       ' → ' ORDER BY date
                   )                            AS history
            FROM sf GROUP BY prop_key
        )
        SELECT g.*, u.match_tier, u.easting AS u_easting, u.northing AS u_northing,
               -- £ per m² of floor area (already limited to 15-1,000 m² in addr_certs), as paid and adjusted
               g.latest_price / g.floor_area     AS price_m2,
               g.latest_adj_price / g.floor_area AS adj_price_m2
        FROM g LEFT JOIN uprn_info u ON u.uprn = g.uprn
        """
    ).to_arrow_table())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Sales history lookup

    Prices come from the sales since 2008 (*Load the data*). Tenure needs more than that: what happened to a home
    when it was **first sold** says a lot about who owns it (see *Every home*), and that sale is often years
    before the window loaded. So `ensure_sales_lookup` builds, once, a table of **every sale since
    `SALES_FROM_YEAR` (2007, the year before EPCs began) matched to its UPRN**, whatever years are loaded:

    1. reads all the Price Paid files from 2007 on (downloading any missing) and groups the sales by address;
    2. matches the addresses to UPRNs with `match_uprns`, the same matching as §1, one batch of postcode areas
       at a time to keep memory down;
    3. writes one row per UPRN to `data/processed/sales_by_uprn.parquet`: number of sales, the **first sale**
       (date, category A/B, new build or not), the latest sale (date, price, category) and the whole history as
       text (e.g. `2016: £150,000 (new) → 2022: £182,000`).

    Category B sales are included (they are the ones that show a company or a buy-to-let mortgage). It takes a
    few minutes and is rebuilt when it is more than 31 days old, so it picks up HM Land Registry's monthly
    releases. Addresses that can't be matched to a UPRN (about 4% nationally, more for flats) are not in it, so
    their homes look as if they never sold.
    """)
    return


@app.function(hide_code=True)
def ensure_sales_lookup(fetch_price_paid, match_uprns, exact):
    """Build SALES_LOOKUP (see above) if it is missing or more than 31 days old. Needs the EPC lookup (`exact`).
    Returns {"ready", "message"}."""
    fresh = SALES_LOOKUP.exists() and time.time() - SALES_LOOKUP.stat().st_mtime < 31 * 86400
    if not exact:
        return {"ready": False, "message": "No sales history lookup (it needs the EPC lookup)."}
    if not fresh:
        files = fetch_price_paid(SALES_FROM_YEAR, date.today().year)
        con = load_sales(files)
        with mo.status.spinner(title="Building the sales history lookup (one-off, a few minutes)…"):
            # Every sale, grouped by address (dropping exact repeats).
            con.execute("""
                CREATE TABLE addr_sales AS
                SELECT pc_key, paon, saon, street, regexp_extract(pc_key, '^[A-Z]+') AS area,
                       list(struct_pack(date, price, category, new_build)) AS sales
                FROM ppd_nominal GROUP BY ALL
            """)
            con.execute("CREATE VIEW ppd AS SELECT * FROM addr_sales")  # what match_uprns reads
            con.execute("""CREATE TABLE uprn_sales (uprn BIGINT, date DATE, price BIGINT,
                                                   category VARCHAR, new_build VARCHAR)""")
            # Batches of postcode areas of up to ~600k addresses each.
            batches, batch, size = [], [], 0
            for area, n in con.sql("SELECT area, count(*) FROM addr_sales GROUP BY 1 ORDER BY 1").fetchall():
                if batch and size + n > 600_000:
                    batches.append(batch)
                    batch, size = [], 0
                batch.append(area)
                size += n
            batches.append(batch)
        with mo.status.progress_bar(total=len(batches), title="Matching every sale since "
                                    f"{SALES_FROM_YEAR} to a UPRN (one-off)") as bar:
            for batch in batches:
                where = "area IN (" + ", ".join(f"'{a}'" for a in batch) + ")"
                match_uprns(con, where, exact=True)
                con.execute(f"""
                    INSERT INTO uprn_sales
                    SELECT DISTINCT a.uprn, s.date, s.price, s.category, s.new_build
                    FROM addr_match a JOIN addr_sales x USING (pc_key, paon, saon, street),
                         unnest(x.sales) AS t(s)
                    WHERE x.{where}
                """)
                bar.update(subtitle=", ".join(batch[:3]) + ("…" if len(batch) > 3 else ""))
        tmp = SALES_LOOKUP.with_suffix(".parquet.part")
        con.execute(f"""
            COPY (
                SELECT uprn,
                       count(*)                     AS n_sales_all,
                       min(date)                    AS first_sale,
                       arg_min(category, date)      AS first_cat,
                       arg_min(new_build, date)     AS first_nb,
                       max(date)                    AS last_sale,
                       arg_max(price, date)         AS last_price,
                       arg_max(category, date)      AS last_cat,
                       string_agg(strftime(date, '%Y') || ': £' || format('{{:,}}', price)
                                  || CASE WHEN new_build = 'Y' THEN ' (new)' ELSE '' END
                                  || CASE WHEN category = 'B' THEN ' [B]' ELSE '' END,
                                  ' → ' ORDER BY date) AS sale_history_all
                FROM uprn_sales GROUP BY uprn ORDER BY uprn
            ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
        """)
        tmp.replace(SALES_LOOKUP)
        con.close()
    n, last = duckdb.connect().sql(f"SELECT count(*), max(last_sale) FROM '{SALES_LOOKUP}'").fetchall()[0]
    return {"ready": True,
            "message": f"Sales history lookup ready: {n:,} properties with a sale since {SALES_FROM_YEAR} "
                       f"(latest {last:%b %Y}), used for tenure whatever years are loaded."}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Every home: the EPC register

    Sales only describe homes that sell. A home also gets an EPC when it is **built or let**, so the register
    also covers most rented homes: private lets since 2008, and social housing, which landlords certify when they
    re-let it or survey their stock. `epc_homes` turns the certificates into **one row per home** (per UPRN), and
    `all_homes` joins that to the sold properties from `properties`.

    **Which homes.** Every UPRN with a certificate in a postcode of the selected local authority (by the
    postcode's current local authority in Code-Point Open, or the certificate's own `local_authority` for retired
    postcodes), plus every UPRN that a sale in the selection was matched to.

    **What each home gets, from its certificates:**

    | Column | From |
    |---|---|
    | `tenure`, `tenure_date` | The **latest certificate whose tenure is known**, and its date; failing that, inferred from the home's sales (see *Tenure from sales*) |
    | `tenure_source`, `tenure_desc` | Where the tenure came from (`recorded`, `corrected`, `reason`, `private sale`, `new-build sale B`, `never sold`), and the text saying so in the details box |
    | `n_sales_all`, `first_sale`, `last_sale`, `sale_history_all` | The home's sales since 2007, from the *Sales history lookup*, whatever years are loaded |
    | `latest_epc`, `latest_reason`, `n_certs` | Date of the latest certificate, why it was made (sale, private let, social let, new build, …), number of certificates |
    | `property_type`, `built_form`, `age_band`, `floor_level` | The latest certificate that records each one. `age_band` is the construction age band (`1950-1966`, `before 1900`), or the year for new builds |
    | `epc_floor_area`, `rooms`, `heated_rooms` | The latest certificate's floor area (15 to 1,000 m²) and numbers of habitable and heated rooms |
    | `epc_history` | Every certificate in date order, e.g. `2010: Private rent (private let) → 2019: Owner-occupied (sale)` |
    | `epc_ptype`, `build_year` | The property type in Price Paid's codes (D/S/T/F/O, from property type + built form), and a year for the age band (its middle; 1890 for *before 1900*) used for colouring |

    **Tenure.** Certificates lodged since about 2012 record the tenure directly: *owner-occupied*, *rented
    (private)*, *rented (social)* or *unknown*. Older certificates have no tenure field, so it is inferred
    from **why the certificate was made** (`epc_tenure_inferred`): a private let → private rent, a social let →
    social rent, a marketed sale → owner-occupied. (Where both exist, 95% of marketed-sale certificates say
    owner-occupied, though some are landlords selling.) New builds are mostly *unknown*: the builder doesn't know
    who will live there.

    **Let certificates that say owner-occupied.** About 5% of certificates made for a let (384,000 in England and
    Wales) record the tenure as *owner-occupied*: an assessor's error (perhaps answering who owns the home rather
    than who lives in it), since an owner-occupier isn't letting it. These count as rented (`epc_contradicts`):
    the sector of the home's latest certificate that records a rented one, else private rent. The history shows
    them as e.g. `2020: Private rent (let; EPC says owner-occupied)`. Without this a correct private-let certificate
    followed months later by a contradictory one (a re-assessment of the same let) made the home owner-occupied.
    Where a home has two certificates on the same day, the one that agrees with its own reason is kept.

    The rules are SQL macros at the top of `epc_homes`, so they can be changed without
    rebuilding the lookup.

    **Tenure from sales.** A new build's only certificate is often the builder's, with tenure *unknown*, and
    nothing forces another one for 10 years: neither its first sale nor a landlord letting it needs a new
    certificate while that one is valid. Whole estates built in the last decade would be unknown. For homes whose
    certificates record no tenure, `epc_homes` uses **how the home was first sold since 2007** (from the *Sales
    history lookup*):

    | Pattern | Tenure given |
    |---|---|
    | Latest sale since 2007 was **category A** (a private buyer at market price), new or not | Owner-occupied (inferred) |
    | Otherwise, first sold **new, category B** (a company, or with a buy-to-let mortgage) | Rented, sector unknown |
    | A new build **never sold** since, with its certificate over a year older than the latest sales | Rented, sector unknown |
    | Anything else | Unknown |

    The rules were checked on new builds that were **later** re-certified with a recorded tenure (after a resale
    or a re-let), grouped by how they were first sold (owner / private rent / social rent):

    | First sale | Wakefield | Leeds |
    |---|---|---|
    | New, category A | 73% / 27% / 1% | 64% / 34% / 2% |
    | New, category B | 13% / 17% / 70% | 20% / 29% / 51% |
    | Never sold | 8% / 20% / 73% | 14% / 43% / 43% |

    (For homes whose first sale since 2007 was not a new build, the same check gives about 60% owner-occupied,
    35% private rent and 3 to 5% social rent, so a private resale is a weaker sign of owner-occupation than a
    private new-build purchase.) So a private purchase is almost never social housing, though a quarter to a
    third of new-build ones were later let privately (an overstatement: a new let needs a certificate, an owner staying put never does). Category B
    purchases are mostly housing associations buying a development's affordable homes, and homes never sold are
    landlord-owned: social housing in Wakefield, split with build-to-rent in Leeds. Those two are therefore
    *rented, sector unknown* rather than social rent. Change the rules in the `k` and final `SELECT` of
    `epc_homes`. A sale that couldn't be matched to a UPRN makes a home look never sold, which errs towards
    *rented* for new flats in particular.

    **How to read it.** A certificate describes the home **on the day it was made**. A home let in 2012 and
    not certified since may since have been sold to an owner-occupier. Homes that sold *after* their latest tenure
    certificate (in any year since 2007) are flagged in the details box. And the register misses homes that haven't been sold, let or
    built since 2008, mostly long-held owner-occupied homes, so **renting looks more common than it is**:
    compare areas with each other rather than reading the shares as true percentages. (In England the register
    covers about 71% of homes.) Social homes whose tenants haven't moved since 2008 can also be missing, so
    social renting can be *under*stated on large, settled estates: in Tower Hamlets the register gives 25% social
    rent among homes with a known tenure, against about 37% in Census 2021.

    One UPRN occasionally covers more than one dwelling (a house and its annex); `epc_homes` treats each UPRN as
    one home and takes its latest certificate.

    `all_homes` then gives one row per home: sold properties (with their sale and EPC columns) plus homes not sold
    in the selection (EPC columns only), filtered by property type and by the year of the latest certificate.
    Price columns are empty for unsold homes, which is why they show grey when colouring by price.
    """)
    return


@app.function(hide_code=True)
def epc_homes(con, area_code, available=True, sales=True):
    """Fill the temp table `homes_epc`: one row per UPRN (see above) for the local authority `area_code` (an ONS
    code, or ALL_EW) plus every UPRN in `uprn_info` (run `match_uprns` first). Returns its row count. With
    `available` False (an older EPC lookup without these columns) the table is left empty. With `sales` (the
    sales history lookup is ready) tenure is also inferred from each home's sales since 2007."""
    if not available:
        con.execute("""
            CREATE OR REPLACE TEMP TABLE homes_epc (
                uprn BIGINT, pc_key VARCHAR, postcode VARCHAR, address1 VARCHAR, epc_address VARCHAR,
                latest_epc DATE, n_certs BIGINT, latest_reason VARCHAR, first_reason VARCHAR, first_epc DATE,
                property_type VARCHAR, built_form VARCHAR, age_band VARCHAR,
                floor_level VARCHAR, epc_floor_area DOUBLE, rooms INTEGER, heated_rooms INTEGER,
                epc_history VARCHAR, epc_ptype VARCHAR, build_year INTEGER, epc_year BIGINT,
                tenure VARCHAR, tenure_source VARCHAR, tenure_date DATE, tenure_desc VARCHAR,
                n_sales_all BIGINT, first_sale DATE, last_sale DATE, sale_history_all VARCHAR,
                easting DOUBLE, northing DOUBLE)
        """)
        return 0
    # Tenure and reason rules (see above): recorded tenure, tenure inferred from the reason, and a short reason.
    con.execute("""
        CREATE OR REPLACE MACRO epc_tenure_recorded(t) AS CASE
            WHEN t LIKE 'owner%' THEN 'Owner-occupied'
            WHEN t LIKE '%private%' THEN 'Private rent'
            WHEN t LIKE '%social%' THEN 'Social rent' END
    """)
    con.execute("""
        CREATE OR REPLACE MACRO epc_tenure_inferred(r) AS CASE
            WHEN r = 'rental (private)' THEN 'Private rent'
            WHEN r = 'rental (social)' THEN 'Social rent'
            WHEN r = 'marketed sale' THEN 'Owner-occupied' END
    """)
    # A certificate made for a let that records owner-occupied contradicts itself (about 5% of let certificates):
    # the reason wins, as an owner-occupier is never letting the home.
    con.execute("""
        CREATE OR REPLACE MACRO epc_contradicts(t, r) AS
            coalesce(r LIKE 'rental%' AND t LIKE 'owner%', FALSE)
    """)
    con.execute("""
        CREATE OR REPLACE MACRO epc_reason(r) AS CASE
            WHEN r IS NULL THEN 'reason not stated'
            WHEN r = 'marketed sale' THEN 'sale'
            WHEN r IN ('non marketed sale', 'non-marketed sale') THEN 'non-marketed sale'
            WHEN r = 'rental (private)' THEN 'private let'
            WHEN r = 'rental (social)' THEN 'social let'
            WHEN r = 'rental' THEN 'let'
            WHEN r = 'new dwelling' THEN 'new build'
            ELSE r END
    """)
    epc = f"read_parquet('{EPC_LOOKUP}')"
    if area_code == ALL_EW:
        uprn_filter = "TRUE"
    else:
        code = area_code.replace("'", "''")
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE area_uprns AS
            SELECT DISTINCT uprn FROM {epc}
            WHERE replace(postcode, ' ', '') IN (SELECT pc_key FROM pc_la WHERE la_code = '{code}')
               OR (la_code = '{code}' AND replace(postcode, ' ', '') NOT IN (SELECT pc_key FROM pc_la))
            UNION SELECT uprn FROM uprn_info
        """)
        uprn_filter = "uprn IN (SELECT uprn FROM area_uprns)"
    sales_ok = bool(sales and SALES_LOOKUP.exists())
    sales_src = (f"read_parquet('{SALES_LOOKUP}')" if sales_ok else
                 "(SELECT NULL::BIGINT AS uprn, NULL::BIGINT AS n_sales_all, NULL::DATE AS first_sale, "
                 "NULL::VARCHAR AS first_cat, NULL::VARCHAR AS first_nb, NULL::DATE AS last_sale, "
                 "NULL::BIGINT AS last_price, NULL::VARCHAR AS last_cat, NULL::VARCHAR AS sale_history_all "
                 "WHERE FALSE)")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE homes_epc AS
        WITH c0 AS (  -- one certificate per home per day: one that agrees with its reason, if any
            SELECT *, replace(postcode, ' ', '') AS pc_key,
                   epc_contradicts(tenure_raw, reason_raw) AS contra,
                   epc_tenure_recorded(tenure_raw) AS t_rec0,
                   epc_reason(reason_raw) AS reason
            FROM {epc}
            WHERE {uprn_filter} AND lodged IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY uprn, lodged
                                       ORDER BY epc_contradicts(tenure_raw, reason_raw),
                                                tenure_raw NULLS LAST, floor_area NULLS LAST) = 1
        ),
        c AS (  -- a let certificate saying owner-occupied takes the home's latest rented sector, else private
            SELECT * EXCLUDE (t_rec0),
                   CASE WHEN contra THEN coalesce(home_rent, 'Private rent') ELSE t_rec0 END AS t_rec,
                   coalesce(CASE WHEN contra THEN coalesce(home_rent, 'Private rent') ELSE t_rec0 END,
                            epc_tenure_inferred(reason_raw)) AS t
            FROM (SELECT *, arg_max(t_rec0, lodged) FILTER (WHERE t_rec0 IN ('Private rent', 'Social rent'))
                                OVER (PARTITION BY uprn) AS home_rent
                  FROM c0)
        ),
        h AS (
            SELECT uprn,
                   arg_max(pc_key, lodged)   AS pc_key,
                   arg_max(postcode, lodged) AS postcode,
                   arg_max(address1, lodged) AS address1,
                   arg_max(concat_ws(', ', nullif(address1, ''), nullif(address2, ''), nullif(address3, '')),
                           lodged)           AS epc_address,
                   max(lodged)               AS latest_epc,
                   count(*)                  AS n_certs,
                   arg_max(reason, lodged)   AS latest_reason,
                   arg_min(reason, lodged)   AS first_reason,
                   min(lodged)               AS first_epc,
                   arg_max(t, lodged) FILTER (WHERE t IS NOT NULL)             AS tenure,
                   arg_max(t_rec IS NULL, lodged) FILTER (WHERE t IS NOT NULL) AS tenure_inferred,
                   arg_max(contra, lodged) FILTER (WHERE t IS NOT NULL)        AS tenure_corrected,
                   max(lodged) FILTER (WHERE t IS NOT NULL)                    AS tenure_date,
                   arg_max(property_type, lodged) FILTER (WHERE property_type IS NOT NULL) AS property_type,
                   arg_max(built_form, lodged) FILTER (WHERE built_form IS NOT NULL)       AS built_form,
                   arg_max(age_band, lodged) FILTER (WHERE age_band IS NOT NULL)           AS age_band,
                   arg_max(floor_level, lodged) FILTER (WHERE floor_level IS NOT NULL)     AS floor_level,
                   arg_max(floor_area, lodged) FILTER (WHERE floor_area BETWEEN 15 AND 1000) AS epc_floor_area,
                   arg_max(rooms, lodged) FILTER (WHERE rooms BETWEEN 1 AND 50)              AS rooms,
                   arg_max(heated_rooms, lodged) FILTER (WHERE heated_rooms BETWEEN 0 AND 50) AS heated_rooms,
                   string_agg(strftime(lodged, '%Y') || ': ' || coalesce(t, 'tenure unknown')
                              || ' (' || reason || CASE WHEN contra THEN '; EPC says owner-occupied' ELSE '' END
                              || ')', ' → ' ORDER BY lodged) AS epc_history
            FROM c GROUP BY uprn
        )
        , s AS (  -- each home's sales since SALES_FROM_YEAR (none if the lookup isn't ready)
            SELECT * FROM {sales_src}
        ),
        k AS (  -- tenure: from the certificates, else from the sales (see "Tenure from sales" above)
            SELECT h.* EXCLUDE (tenure, tenure_inferred, tenure_corrected, tenure_date),
                   s.n_sales_all, s.first_sale, s.first_cat, s.first_nb, s.last_sale, s.last_cat,
                   s.sale_history_all,
                   CASE WHEN h.tenure IS NOT NULL AND h.tenure_corrected THEN 'corrected'
                        WHEN h.tenure IS NOT NULL AND NOT h.tenure_inferred THEN 'recorded'
                        WHEN h.tenure IS NOT NULL THEN 'reason'
                        WHEN s.last_cat = 'A' THEN 'private sale'
                        WHEN s.first_nb = 'Y' AND s.first_cat = 'B' THEN 'new-build sale B'
                        WHEN {sales_ok} AND s.uprn IS NULL AND h.first_reason = 'new build'
                             AND h.first_epc < (SELECT max(last_sale) FROM {sales_src}) - INTERVAL 1 YEAR
                             THEN 'never sold'
                   END AS tenure_source,
                   h.tenure AS epc_tenure, h.tenure_date AS epc_tenure_date
            FROM h LEFT JOIN s USING (uprn)
        )
        SELECT k.* EXCLUDE (epc_tenure, epc_tenure_date, first_cat, first_nb, last_cat),
               CASE WHEN tenure_source IN ('recorded', 'reason', 'corrected') THEN epc_tenure
                    WHEN tenure_source = 'private sale' THEN 'Owner-occupied'
                    WHEN tenure_source IN ('new-build sale B', 'never sold') THEN 'Rented, sector unknown'
               END AS tenure,
               CASE WHEN tenure_source IN ('recorded', 'reason', 'corrected') THEN epc_tenure_date
                    WHEN tenure_source = 'private sale' THEN last_sale
                    WHEN tenure_source = 'new-build sale B' THEN first_sale
                    WHEN tenure_source = 'never sold' THEN first_epc END AS tenure_date,
               -- the details-box text for tenure: what it is and where it came from
               CASE tenure_source
                    WHEN 'recorded' THEN epc_tenure || ' (EPC of ' || year(epc_tenure_date) || ')'
                    WHEN 'reason' THEN epc_tenure || ' (EPC of ' || year(epc_tenure_date)
                                       || ', inferred from why it was made)'
                    WHEN 'corrected' THEN epc_tenure || ' (EPC of ' || year(epc_tenure_date)
                                       || ', made for a let but saying owner-occupied)'
                    WHEN 'private sale' THEN 'Owner-occupied (inferred: bought '
                                       || CASE WHEN first_nb = 'Y' AND n_sales_all = 1 THEN 'new ' ELSE '' END
                                       || 'by a private buyer in ' || year(last_sale) || '; could be a landlord)'
                    WHEN 'new-build sale B' THEN 'Rented, sector unknown (inferred: bought new in '
                                       || year(first_sale) || ' by a company, often a housing association, or '
                                       || 'with a buy-to-let mortgage)'
                    WHEN 'never sold' THEN 'Rented, sector unknown (inferred: built ' || year(first_epc)
                                       || ' and not sold since; social or build-to-rent)'
               END || CASE WHEN tenure_source IN ('recorded', 'reason', 'corrected') AND last_sale > epc_tenure_date
                           THEN '. Sold in ' || year(last_sale) || ', since then: may have changed' ELSE '' END
               AS tenure_desc,
               CASE WHEN property_type IN ('Flat', 'Maisonette') THEN 'F'
                    WHEN property_type IN ('House', 'Bungalow') THEN
                        CASE WHEN built_form = 'Detached' THEN 'D'
                             WHEN built_form = 'Semi-Detached' THEN 'S'
                             WHEN built_form ILIKE '%terrace%' THEN 'T'
                             ELSE 'O' END
                    ELSE 'O' END AS epc_ptype,
               CASE WHEN age_band LIKE 'before%' THEN 1890
                    WHEN regexp_full_match(age_band, '\\d{{4}}-\\d{{4}}')
                         THEN (left(age_band, 4)::INTEGER + right(age_band, 4)::INTEGER) // 2
                    WHEN regexp_full_match(age_band, '\\d{{4}} onwards') THEN left(age_band, 4)::INTEGER + 2
                    WHEN regexp_full_match(age_band, '\\d{{4}}') AND age_band::INTEGER BETWEEN 1700 AND 2100
                         THEN age_band::INTEGER
               END AS build_year,
               year(latest_epc) AS epc_year,
               u.easting, u.northing
        FROM k LEFT JOIN read_parquet('{OS_UPRN_PARQUET}') u USING (uprn)
    """)
    return con.sql("SELECT count(*) FROM homes_epc").fetchall()[0][0]


@app.function(hide_code=True)
def all_homes(con, props, ptypes, min_epc_year, sold_only):
    """One row per home: the sold properties `props` joined to `homes_epc` by UPRN, plus (unless `sold_only`)
    the homes not sold in the selection, of property types `ptypes` and with a certificate since `min_epc_year`."""
    types = ", ".join(f"'{t}'" for t in (ptypes or ["D", "S", "T", "F"]))
    keep = "sold" if sold_only else f"sold OR (epc_ptype IN ({types}) AND epc_year >= {int(min_epc_year)})"
    con.register("_props", props.to_arrow())
    try:
        return pl.from_arrow(con.sql(
            f"""
            SELECT * FROM (
                SELECT p.prop_key IS NOT NULL                AS sold,
                       coalesce(p.prop_key, 'U' || h.uprn)  AS prop_key,
                       coalesce(p.uprn, h.uprn)             AS uprn,
                       coalesce(p.pc_key, h.pc_key)         AS pc_key,
                       coalesce(p.postcode, h.postcode)     AS postcode,
                       coalesce(p.paon, upper(h.address1))  AS paon,
                       coalesce(p.saon, '')                 AS saon,
                       coalesce(p.street, '')               AS street,
                       p.town, h.epc_address,
                       coalesce(p.ptype, h.epc_ptype)       AS ptype,
                       p.tenure AS lease, p.new_build, p.latest_price, p.latest_adj_price,
                       p.floor_area AS sale_floor_area, p.floor_area_epc_date, p.hpi_match, p.hpi_series,
                       p.latest_date, coalesce(p.n_sales, 0) AS n_sales, p.history, p.price_m2, p.adj_price_m2,
                       coalesce(h.epc_floor_area, p.floor_area) AS floor_area,
                       coalesce(p.u_easting, h.easting)     AS u_easting,
                       coalesce(p.u_northing, h.northing)   AS u_northing,
                       h.* EXCLUDE (uprn, pc_key, postcode, address1, epc_address, easting, northing)
                FROM _props p FULL JOIN homes_epc h ON p.uprn = h.uprn
            ) WHERE {keep}
            """
        ).to_arrow_table())
    finally:
        con.unregister("_props")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Coordinates and spreading

    `locate` gives every property a position in British National Grid `(easting, northing)` **metres**:

    - **exact**: the UPRN's own coordinate from OS Open UPRN, if `match_uprns` matched it;
    - otherwise **postcode-level**: the postcode centre from Code-Point Open. Properties whose postcode isn't in
      Code-Point Open (retired postcodes) have no coordinate and are left off the map.

    **Spreading.** Many properties end up on exactly the same spot: all the postcode-level ones in a postcode, and
    all the flats in one building (a block of flats has one UPRN coordinate shared by every flat). With spreading
    on, each gets a different position on a **sunflower spiral** around that spot (item *i* at radius
    spacing × √*i*, angle *i* × the golden angle; 5 m spacing for postcode-level, 2.5 m for exact stacked flats;
    the first one stays in the centre). Properties are ordered by street and house number first, so neighbours
    land near each other. Working in metres keeps this simple.

    Finally the metres are converted to latitude/longitude (WGS84), which the map needs. It returns the located
    properties and the counts of exact, postcode-level and unplaced ones.
    """)
    return


@app.function(hide_code=True)
def locate(props, postcodes, spread=True):
    """Add easting/northing (BNG), lon/lat and `exact` to `props`; drop the ones that can't be placed.

    Returns (located, {"exact", "postcode", "none"} counts)."""
    j = (
        props
        .join(postcodes.rename({"easting": "pc_e", "northing": "pc_n"}), on="pc_key", how="left")
        .with_columns(
            exact=pl.col("u_easting").is_not_null(),
            easting=pl.coalesce("u_easting", "pc_e"),
            northing=pl.coalesce("u_northing", "pc_n"),
        )
    )
    located = j.filter(pl.col("easting").is_not_null())
    n_exact = int(located["exact"].sum())
    counts = {"exact": n_exact, "postcode": located.height - n_exact, "none": j.height - located.height}

    # Group properties that sit on the same spot, in a sensible order (street, house number).
    located = located.with_columns(
        loc_key=pl.when(pl.col("exact"))
        .then(pl.concat_str([pl.lit("U"), pl.col("easting").cast(pl.String), pl.col("northing").cast(pl.String)], separator="_"))
        .otherwise(pl.concat_str([pl.lit("P"), pl.col("pc_key")])),
        house_no=pl.col("paon").str.extract(r"^(\d+)", 1).cast(pl.Int64, strict=False),
    ).sort("loc_key", "street", "house_no", "paon", "saon", nulls_last=True)
    if spread:
        # Sunflower spiral: item i sits at radius spacing*sqrt(i), angle i*golden_angle.
        golden_angle = 2.399963229728653
        located = located.with_columns(
            _i=pl.int_range(pl.len()).over("loc_key").cast(pl.Float64),
            _spacing=pl.when(pl.col("exact")).then(2.5).otherwise(5.0),
        ).with_columns(
            _r=pl.col("_spacing") * pl.col("_i").sqrt(),
            _theta=pl.col("_i") * golden_angle,
        ).with_columns(
            easting=pl.col("easting") + pl.col("_r") * pl.col("_theta").cos(),
            northing=pl.col("northing") + pl.col("_r") * pl.col("_theta").sin(),
        ).drop("_i", "_spacing", "_r", "_theta")

    # British National Grid (EPSG:27700) -> WGS84 lon/lat (EPSG:4326)
    tf = Transformer.from_crs(27700, 4326, always_xy=True)
    lon, lat = tf.transform(located["easting"].to_numpy(), located["northing"].to_numpy())
    return located.with_columns(lon=pl.Series(lon), lat=pl.Series(lat)), counts


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Map rules

    **Every map in this notebook is made with `new_map`**, so that they all behave the same way. Use it for any new
    map rather than lonboard's `Map`. The rules:

    1. **Zoom needs ⌘ (or Ctrl) + scroll.** A plain scroll over a map scrolls the notebook, so scrolling down the
       page doesn't get caught on a map. A short hint appears on the map when that happens. (A trackpad pinch also
       zooms: the browser sends it as Ctrl + scroll.)
    2. **No tilting or rotating.** Right-drag and Ctrl-drag, which would tilt and rotate the map, are switched off,
       and so is the compass button. Drag to pan.
    3. **No side panel on click.** lonboard's panel of the clicked point's data is switched off.
    4. **The details box stays inside the map.** Near the right or bottom edge it opens to the left of or above the
       cursor instead of running off the map.
    5. **Details on click, not hover.** Clicking a point shows its details box, in the same place relative to the
       cursor that a hover box would have. It stays until the next click (on another point, or on empty map to
       close it), a drag, a zoom or Esc. Points still light up on hover, to show what a click would pick.

    lonboard has no settings for 1, 2, 4 and 5, so `new_map` uses a small subclass of its `Map` (`_RuledMap`). Its
    browser code is lonboard's own, plus a few lines (`_MAP_RULES_JS`) that run on each map once it is drawn: they
    stop plain scrolls and right/Ctrl-drags from reaching the map, move the hover box back inside the map
    whenever it would spill over, keep it hidden, and on a click show a copy of it that stays put. If a lonboard upgrade changes its code so the rules can't be
    attached, `new_map` falls back to a plain lonboard map with a warning, and the rules need updating.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Runs in the browser on each map's element (`el`) once lonboard has drawn it. Capture-phase listeners on `el`
    # see events before the map does, so stopping them here means the map never sees them.
    _MAP_RULES_JS = r"""
    function __applyMapRules(el) {
      if (getComputedStyle(el).position === "static") el.style.position = "relative";

      // 1. Zoom only with cmd/ctrl + scroll; a plain scroll goes to the page, with a short hint.
      const hint = document.createElement("div");
      hint.textContent = (navigator.platform || "").includes("Mac") ? "Hold ⌘ and scroll to zoom" : "Hold Ctrl and scroll to zoom";
      Object.assign(hint.style, {
        position: "absolute", left: "50%", top: "50%", transform: "translate(-50%, -50%)", zIndex: 10,
        padding: "8px 14px", borderRadius: "6px", background: "rgba(0,0,0,0.65)", color: "white",
        font: "14px sans-serif", pointerEvents: "none", opacity: "0", transition: "opacity 0.3s",
      });
      el.appendChild(hint);
      let hintTimer;
      el.addEventListener("wheel", (e) => {
        if (e.metaKey || e.ctrlKey) return;
        e.stopPropagation();
        hint.style.opacity = "1";
        clearTimeout(hintTimer);
        hintTimer = setTimeout(() => { hint.style.opacity = "0"; }, 900);
      }, { capture: true });

      // 2. No tilt or rotate: drop right-button and ctrl+left drags before the map sees them (new_map also drops the compass).
      const noRotate = (e) => { if (e.button === 2 || e.ctrlKey) e.stopPropagation(); };
      for (const type of ["pointerdown", "mousedown"]) el.addEventListener(type, noRotate, { capture: true });
      el.addEventListener("contextmenu", (e) => e.stopPropagation(), { capture: true });

      // 4. Keep the hover box inside the map: deck.gl puts its top-left at the cursor; flip it left/up near the edges.
      const placeTooltip = (tip) => {
        const m = /translate\(([-\d.]+)px,\s*([-\d.]+)px\)/.exec(tip.style.transform || "");
        if (!m || tip.style.display === "none" || tip.style.transform === tip.dataset.placed) return;
        const x = parseFloat(m[1]), y = parseFloat(m[2]);
        const box = tip.parentElement, w = tip.offsetWidth, h = tip.offsetHeight;
        const W = box.clientWidth, H = box.clientHeight, gap = 12;
        const nx = x + gap + w > W ? Math.max(0, x - gap - w) : x + gap;
        const ny = y + gap + h > H ? Math.max(0, y - gap - h) : y + gap;
        tip.dataset.placed = `translate(${nx}px, ${ny}px)`;
        tip.style.transform = tip.dataset.placed;
      };
      const isTip = (n) => n.classList && (n.classList.contains("deck-tooltip") || n.classList.contains("lonboard-tooltip"));
      new MutationObserver((records) => {
        for (const r of records) {
          const t = r.target;  // deck.gl's tooltip; lonboard renames it "lonboard-tooltip"
          if (!isTip(t) || t.dataset.pinned) continue;
          placeTooltip(t);
          // 5. ... and keep the live hover box invisible: it is only shown, as a copy, on click (below).
          if (t.style.visibility !== "hidden") t.style.visibility = "hidden";
        }
      }).observe(el, { subtree: true, attributes: true, attributeFilter: ["style"] });

      // 5. Details on click, not hover: a click on a point shows a copy of the (hidden) hover box exactly where it
      // would have appeared, and it stays until the next click, a drag, a zoom or Esc.
      let pinned = null, down = null;
      const unpin = () => { if (pinned) { pinned.remove(); pinned = null; } };
      el.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; }, { capture: true });
      el.addEventListener("pointermove", (e) => {
        if (e.buttons && down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) unpin();
      }, { capture: true });
      el.addEventListener("wheel", (e) => { if (e.metaKey || e.ctrlKey) unpin(); }, { capture: true });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape") unpin(); });
      el.addEventListener("click", (e) => {
        if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;  // that was a drag
        unpin();
        const tip = [...el.querySelectorAll(".deck-tooltip, .lonboard-tooltip")].find((t) => !t.dataset.pinned);
        if (!tip || tip.style.display === "none" || !tip.textContent.trim()) return;  // clicked empty map
        placeTooltip(tip);
        pinned = tip.cloneNode(true);
        pinned.dataset.pinned = "1";
        pinned.style.visibility = "visible";
        tip.parentElement.appendChild(pinned);
      }, { capture: true });
    }
    """

    def _build_ruled_esm():
        """lonboard's browser code, with its default export wrapped so the rules above run on each map."""
        import lonboard as _lonboard

        source = Path(_lonboard.__file__).parent / "static" / "index.js"  # what lonboard's Map loads
        if not source.exists():
            return None
        js = source.read_text(encoding="utf-8")
        import re as _re

        exports = _re.findall(r"export\{(\w+) as default\};?", js)
        if len(exports) != 1:
            return None
        wrapper = (
            _MAP_RULES_JS + "\nconst __lonboard = " + exports[0] + ";\n"
            "export default { ...__lonboard, render(ctx) { const out = __lonboard.render(ctx); "
            "__applyMapRules(ctx.el); return out; } };"
        )
        js = _re.sub(r"export\{\w+ as default\};?", lambda _m: wrapper, js)
        return js

    _ruled_esm = _build_ruled_esm()


    class _RuledMap(Map):
        """lonboard's Map with the map rules attached (see above)."""

        if _ruled_esm is not None:
            _esm = _ruled_esm


    def new_map(layers, view_state=None, height=700):
        """A lonboard map that follows the map rules: cmd/ctrl + scroll to zoom, no tilt/rotate, no click side
        panel, details box on click, kept inside the map. Use this for every map in the notebook."""
        if _ruled_esm is None:
            print("⚠️ Couldn't attach the map rules to this lonboard version; using a plain lonboard map.")
        # Fresh controls for each map (lonboard's defaults are shared between maps), without the compass.
        from lonboard.controls import FullscreenControl, NavigationControl, ScaleControl

        return _RuledMap(
            layers, show_tooltip=True, show_side_panel=False, height=height, view_state=view_state,
            controls=(FullscreenControl(), NavigationControl(show_compass=False), ScaleControl()),
        )

    return (new_map,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Drawing the map

    `homes_map` draws the located homes (from `all_homes`) on §1's [lonboard](https://developmentseed.org/lonboard/)
    map and returns its legend.

    - **One map, updated in place.** The map is made once (`homes_view`) and each change of control swaps its
      layer, rather than drawing a new map. Each map uses two WebGL contexts (one for the basemap, one for the
      pins), browsers allow only about 16 per page, and old maps aren't released straight away, so redrawing
      the map on every change made the browser drop the oldest context after a few changes. That was often the
      live map's basemap, which then disappeared and left the pins on white.

    - **Details box** (on click, see *Map rules*). lonboard's tooltip shows every column of the table, labelled by its column name, so the
      homes are turned into readable columns first: address; tenure from the EPC register (with the year of
      the certificate, whether it was inferred, and a warning if the home has sold since); the home (EPC property
      type, built form, floor level), its age band, floor area and rooms; the EPC history; then, for homes sold
      since 2008, the latest sale price and its HPI-adjusted value, Price Paid property type, freehold or
      leasehold, new build, sale history, floor area at the sale, £/m²; and whether the location is exact.
    - **Colour** (`COLOUR_OPTIONS`, chosen in §1's *Colour by*):
      - *categories* (tenure; property type folded into three groups): three colours from a palette checked for
        colour-blind separation on a map, where every colour sits next to every other. Three is the most that
        stay distinguishable for all readers, which is why property type is folded to detached/semi, terraced,
        and flats. Unknown is grey. The legend gives each category's count and share of the pins;
      - *numbers* (prices, £/m², floor area, rooms, age, year of the latest EPC): a viridis-like ramp, on a log
        scale for prices, £/m² and floor area, clipped to the 2nd–98th percentile of the pins that have a value,
        so a few extreme homes don't wash out everything else. Pins without a value (homes not sold since
        2008, when colouring by price) are grey, and the legend says what share they are.
    - **View.** Zoomed to where most of the pins are whenever the set of homes changes (area or filters), and left
      where you put it when only the colour or spreading changes. A handful of rows in the raw data have a postcode
      far from the rest of their district, so it fits the 1st–99th percentile box rather than the full extent (the
      stray pins are still there if you zoom out).
    """)
    return


@app.cell(hide_code=True)
def _():
    # What "Colour by" can show: column of `all_homes` -> (kind, log scale, how to print a value).
    COLOUR_OPTIONS = {
        "tenure":           ("category", None, None),
        "ptype_group":      ("category", None, None),
        "latest_adj_price": ("number", True, "£{:,.0f}"),
        "latest_price":     ("number", True, "£{:,.0f}"),
        "adj_price_m2":     ("number", True, "£{:,.0f}"),
        "price_m2":         ("number", True, "£{:,.0f}"),
        "floor_area":       ("number", True, "{:,.0f} m²"),
        "rooms":            ("number", False, "{:.0f} rooms"),
        "build_year":       ("number", False, "{:.0f}"),
        "epc_year":         ("number", False, "{:.0f}"),
    }
    # Category colours (validated for colour-blind separation, all pairs) and grey for unknown.
    CATEGORY_COLOURS = {
        "tenure": {"Owner-occupied": (42, 120, 214), "Private rent": (235, 104, 52), "Social rent": (27, 175, 122),
                   "Rented, sector unknown": (95, 95, 95)},  # dark grey: rented, but not which kind
        "ptype_group": {"Detached or semi": (42, 120, 214), "Terraced": (235, 104, 52),
                        "Flat or maisonette": (27, 175, 122)},
    }
    GREY = (175, 175, 175)  # unknown


    def homes_map(the_map, located, ref_label, years_label, colour_by="tenure", colour_label=None, refit=True):
        """Draw the located homes (`all_homes` then `locate`) on `the_map` (made once by `new_map`; see *Drawing
        the map*), coloured by `colour_by`, a key of COLOUR_OPTIONS, and return the legend. `ref_label` is the
        HPI reference month (e.g. "Sep 2026"), `years_label` the sales window (e.g. "since 2008");
        `colour_label` names the colour in the legend. With `refit` the view moves to fit the pins."""
        type_names = {"D": "Detached", "S": "Semi-detached", "T": "Terraced",
                      "F": "Flat/maisonette", "O": "Other"}
        lease_names = {"F": "Freehold", "L": "Leasehold"}

        def money(col):
            return pl.Series([f"£{v:,.0f}" if v is not None else "" for v in located[col]])

        sold = pl.col("sold")
        sale_address = pl.concat_str(
            [pl.col("saon").str.to_titlecase(), pl.col("paon").str.to_titlecase(),
             pl.col("street").str.to_titlecase(), pl.col("town").str.to_titlecase(), pl.col("postcode")],
            separator=", ", ignore_nulls=True,
        ).str.replace_all(r"(, ){2,}", ", ").str.replace_all(r"^, |, $", "")
        t = located.with_columns(
            address=pl.when(sold & pl.col("town").is_not_null()).then(sale_address)
            .otherwise(pl.concat_str([pl.col("epc_address"), pl.col("postcode")], separator=", ", ignore_nulls=True)),
            ptype_group=pl.col("ptype").replace_strict(
                {"D": "Detached or semi", "S": "Detached or semi", "T": "Terraced", "F": "Flat or maisonette"},
                default=None),
            year_str=pl.col("tenure_date").dt.year().cast(pl.String),
        )
        blank = pl.lit("")
        tbl = t.select(
            pl.col("address").alias("Address"),
            pl.col("tenure_desc").fill_null("unknown (no EPC records it, and no sale to infer it from)")
            .alias("Tenure"),
            # built form only for houses: for flats the EPC's built form describes the block
            pl.concat_str([pl.col("property_type"),
                           pl.when(pl.col("property_type").is_in(["Flat", "Maisonette"])).then(None)
                           .otherwise(pl.col("built_form")),
                           pl.lit("floor: ") + pl.col("floor_level")], separator=", ", ignore_nulls=True)
            .fill_null("").alias("Home (EPC)"),
            pl.col("age_band").fill_null("").alias("Built"),
            pl.when(pl.col("floor_area").is_not_null())
            .then(pl.col("floor_area").round(0).cast(pl.Int64).cast(pl.String) + pl.lit(" m²"))
            .otherwise(blank).alias("Floor area (latest EPC)"),
            pl.concat_str([pl.col("rooms").cast(pl.String) + pl.lit(" habitable"),
                           pl.col("heated_rooms").cast(pl.String) + pl.lit(" heated")],
                          separator=", ", ignore_nulls=True).fill_null("").alias("Rooms"),
            pl.when(pl.col("n_certs").is_not_null())
            .then(pl.col("epc_history") + pl.lit("  [") + pl.col("n_certs").cast(pl.String) + pl.lit(" EPC")
                  + pl.when(pl.col("n_certs") > 1).then(pl.lit("s")).otherwise(blank) + pl.lit("]"))
            .otherwise(pl.lit("no EPC found")).alias("EPC history"),
            # Sale details folded into three rows, so unsold homes don't get a column of blanks.
            pl.when(sold).then(
                pl.lit(money("latest_price")) + pl.lit(" in ") + pl.col("latest_date").dt.year().cast(pl.String)
                + pl.when(pl.col("latest_adj_price").is_not_null())
                .then(pl.lit(" (") + pl.lit(money("latest_adj_price")) + pl.lit(f" at {ref_label} prices)"))
                .otherwise(blank)
                + pl.lit(" · ")
                + pl.concat_str([pl.col("ptype").replace_strict(type_names, default="Other"),
                                 pl.col("lease").replace_strict(lease_names, default=None),
                                 pl.when(pl.col("new_build") == "Y").then(pl.lit("new build"))],
                                separator=", ", ignore_nulls=True)
            ).otherwise(pl.lit(f"not sold {years_label}")).alias(f"Latest sale {years_label}"),
            pl.col("history").fill_null("").alias(f"Sale history [at {ref_label} prices]"),
            pl.col("sale_history_all").fill_null(f"none found since {SALES_FROM_YEAR}")
            .alias(f"All sales since {SALES_FROM_YEAR} [B: category B]"),
            pl.when(pl.col("price_m2").is_not_null())
            .then(pl.lit(money("price_m2")) + pl.lit(" as paid, ") + pl.lit(money("adj_price_m2"))
                  + pl.lit(f" at {ref_label} prices (") + pl.col("sale_floor_area").round(0).cast(pl.Int64)
                  .cast(pl.String) + pl.lit(" m², EPC of ")
                  + pl.col("floor_area_epc_date").dt.year().cast(pl.String) + pl.lit(")"))
            .otherwise(blank).alias("£/m² at sale"),
            pl.when(pl.col("exact")).then(pl.lit("exact (property ID)"))
            .otherwise(pl.lit("approx. (postcode level)")).alias("Location"),
        )

        kind, log, fmt = COLOUR_OPTIONS[colour_by]
        n = located.height
        if kind == "category":
            palette = CATEGORY_COLOURS[colour_by]
            labels = t[colour_by].to_list()
            colors = np.array([[*palette.get(v, GREY), 210 if v in palette else 140] for v in labels], dtype=np.uint8)
            counts = {k: sum(1 for v in labels if v == k) for k in palette}
            other = n - sum(counts.values())
            swatch = ('<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                      'background:rgb({},{},{});vertical-align:middle;margin-right:4px"></span>')
            items = [(swatch.format(*palette[k]), k, c) for k, c in counts.items()]
            items.append((swatch.format(*GREY), "Unknown / other", other))
            legend = mo.md(
                f'<div style="font-size:0.85em"><b>{colour_label or colour_by}</b><br>'
                + " &nbsp; ".join(f"{s}{k}: {c:,} ({c / max(n, 1):.0%})" for s, k, c in items)
                + "</div>"
            )
        else:
            stops = np.array([[68, 1, 84], [65, 68, 135], [42, 120, 142],
                              [34, 168, 132], [122, 209, 81], [253, 231, 37]], dtype=float)
            vals = located[colour_by].cast(pl.Float64).to_numpy() if n else np.array([])
            has = np.isfinite(vals) & ((vals > 0) if log else True)
            scaled = np.full(len(vals), np.nan)
            scaled[has] = np.log10(vals[has]) if log else vals[has]
            lo, hi = np.percentile(scaled[has], [2, 98]) if has.any() else (0, 1)
            u = np.clip((np.nan_to_num(scaled) - lo) / max(hi - lo, 1e-9), 0, 1)
            x = np.linspace(0, 1, len(stops))
            rgb = np.stack([np.interp(u, x, stops[:, k]) for k in range(3)], axis=1)
            colors = np.column_stack([rgb, np.full(len(u), 210)])
            colors[~has] = [*GREY, 120]
            colors = colors.astype(np.uint8)
            unscale = (lambda v: 10 ** v) if log else (lambda v: v)
            grad = ", ".join(f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stops)
            missing = (
                f'<div style="font-size:0.85em;margin-top:2px"><span style="display:inline-block;width:10px;'
                f'height:10px;border-radius:50%;background:rgb(175,175,175);vertical-align:middle"></span> '
                f'no value: {(~has).mean():.1%} of pins</div>' if n and (~has).any() else ""
            )
            legend = mo.md(
                f"""
                <div style="max-width:420px">
                <div style="height:12px;border-radius:3px;background:linear-gradient(to right,{grad})"></div>
                <div style="display:flex;justify-content:space-between;font-size:0.85em">
                <span>{fmt.format(unscale(lo))}</span><span>{colour_label or colour_by}</span><span>{fmt.format(unscale(hi))}</span></div>
                {missing}
                </div>
                """
            )

        gdf = gpd.GeoDataFrame(
            tbl.to_pandas(),
            geometry=shapely.points(located["lon"].to_numpy(), located["lat"].to_numpy()),
            crs="EPSG:4326",
        )
        layer = ScatterplotLayer.from_geopandas(
            gdf,
            get_fill_color=colors,
            get_radius=5, radius_units="meters",
            radius_min_pixels=2.5, radius_max_pixels=9,
            pickable=True, auto_highlight=True,
            highlight_color=[255, 255, 255, 255],
        )
        # Replace the map's layer in place (the map itself, and its WebGL contexts, are kept).
        the_map.layers = (layer,)
        # Zoom to the 1st-99th percentile box of the pins (see above).
        if refit and n:
            x0, x1 = np.percentile(located["lon"].to_numpy(), [1, 99])
            y0, y1 = np.percentile(located["lat"].to_numpy(), [1, 99])
            lat_mid = (y0 + y1) / 2
            span = max(x1 - x0, (y1 - y0) / np.cos(np.radians(lat_mid)), 0.002)
            view = {"longitude": float((x0 + x1) / 2), "latitude": float(lat_mid),
                    "zoom": float(np.clip(np.log2(650 * 360 / (512 * span)) - 0.3, 3, 17))}
            # A map already on screen only moves with fly_to; one not yet drawn starts from view_state. Do both.
            the_map.set_view_state(MapViewState(**view))
            the_map.fly_to(**view, duration=800)
        return legend

    return (homes_map,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Filling in prices for homes that haven't sold

    §1b gives every home a value at today's prices. A home that has sold since 2008 keeps its own latest sale,
    adjusted to today (see *Adjusting prices to today*). For the rest, `impute_prices` estimates a **£/m²** from
    sales around it and multiplies it by the home's floor area from its latest EPC. Homes with no floor area (very
    few: nearly every home in the EPC register has one) get an estimated **price** from the same rules instead.

    **The rules, in order: the first that applies is used** (`price_source`):

    | `price_source` | Rule |
    |---|---|
    | `sale` | The home's own latest sale since 2008, adjusted to today. |
    | `postcode` | At least `IMPUTE_MIN_POSTCODE` (2) sales of the same type (house or flat) in the home's postcode: their weighted median £/m². |
    | `nearby, same tenure mix` | The `IMPUTE_K` (10) nearest sales of the same type in postcodes in the same **tenure-mix band** as the home's. At least `IMPUTE_MIN_K` (3) of them must lie within `IMPUTE_MAX_M` (1 km). |
    | `nearby, any tenure mix` | The same, from any postcode, where there are too few in the same band. |
    | `none` | Fewer than 3 sales of the same type within 1 km: no estimate (grey on the map). |

    - **Type.** Houses (including bungalows) and flats (including maisonettes) are kept apart, since a flat's £/m²
      is not a house's. The type is the sale's for sold homes, the EPC's otherwise.
    - **Tenure-mix band.** The postcode's share of social-rent homes among the EPC homes whose tenure is known
      (`social_share`): under 25%, 25–50%, or 50% or more (`SOCIAL_BANDS`). Where a postcode has fewer than 3 homes
      with a known tenure, the share is taken over the 15 nearest homes with one (within 500 m).
    - **Weights.** Each sale counts `0.5 ^ (age / IMPUTE_HALF_LIFE)`, where age is in years before the latest
      sale in the data: a sale from 10 years ago counts half as much as one from this year, and one from 2008
      about a third as much. Within a group, the weighted median is the price at which half the weight is above
      and half below.
    - **Which sales count.** Category A sales only, unless §1 includes category B, and only those with a £/m²
      between £100 and £30,000, which leaves out the few with a mistyped floor area.

    **Why these rules.** They were chosen by hiding each sale in Wakefield and estimating it from the others (the
    check at the end of §1b repeats this for any local authority):

    - **Street names were tried and dropped.** Estate roads are long and often run across the boundary between
      two estates, so one sale on the street can come from the wrong side. Where the street and the nearest sales
      disagreed by more than 20%, the street's estimate was typically 22% out, against 18.5% for the postcode or
      the nearest sales. A postcode covers about 15 homes and rarely spans a boundary.
    - **Averages over large areas overstate estates the most.** In postcodes that are mostly social housing,
      Wakefield's median £/m² (by house or flat) overstated sold homes by 39%, against 7% for the 10 nearest
      sales and 3% for these rules.
    - **The tenure-mix band handles estates with no sales of their own.** With every sale in a home's own postcode
      hidden, the 10 nearest sales overstated homes in mostly social postcodes by 9%, and these rules by 2%, with
      the same accuracy elsewhere (typically 15% out in both cases).
    - **A regression model did no better.** Predicting £/m² from the home's size, type, age and its postcode's
      tenure mix, then adjusting by nearby sales, was about as accurate but under-estimated estates by 2–4%,
      and is harder to explain. It is kept in the check for comparison.

    Each estimate also records how many sales it used (`n_used`), how far away the furthest was (`used_radius_m`,
    for the nearby rules) and the years they span (`used_from`, `used_to`), which the details box shows.
    `estimate_from_donors` does the work for both the estimates and the check; `social_shares` reads each
    postcode's tenure from `homes_epc`.
    """)
    return


@app.function(hide_code=True)
def weighted_median_rows(v, w):
    """Weighted median of each row of `v` with weights `w` (weight 0 = left out). NaN for rows with no weight."""
    v = np.where(w > 0, v, np.inf)  # left-out values sort last
    order = np.argsort(v, axis=1)
    v = np.take_along_axis(v, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), axis=1)
    total = cw[:, -1]
    out = v[np.arange(len(v)), np.argmax(cw >= total[:, None] / 2, axis=1)]
    return np.where(total > 0, out, np.nan)


@app.function(hide_code=True)
def social_shares(con):
    """Each postcode's homes with a known tenure (owner-occupied, private or social rent) and how many are
    social rent, from `homes_epc` (run `epc_homes` first)."""
    return pl.from_arrow(con.sql("""
        SELECT pc_key,
               count(*) FILTER (WHERE tenure IN ('Owner-occupied', 'Private rent', 'Social rent')) AS n_known,
               count(*) FILTER (WHERE tenure = 'Social rent') AS n_social
        FROM homes_epc WHERE pc_key IS NOT NULL GROUP BY 1
    """).to_arrow_table())


@app.function(hide_code=True)
def estimate_from_donors(t, d, exclude=None, tiers=("postcode", "band", "any"), k=None):
    """Estimate a value for each target from the donors (sold homes), by the rules in *Filling in prices*.

    `t` and `d` are dicts of numpy arrays: x, y (metres), pc (postcode), grp (house/flat), band (0-2, -1 unknown),
    and for donors also val (the value: log £/m² or log price), w (weight) and year. `exclude` leaves out, for
    each target, the donor that is itself ("self": `t` must be `d`) or every donor in its postcode ("postcode",
    which also skips the postcode rule): used by the check. `tiers` picks which rules to try, in order.
    Returns a dict of arrays: est (same scale as val, NaN if none), tier (0 none, 1 postcode, 2 same band,
    3 any band), n, radius, year_from, year_to."""
    k = k or IMPUTE_K
    nt = len(t["x"])
    out = {"est": np.full(nt, np.nan), "tier": np.zeros(nt, np.int8), "n": np.zeros(nt, np.int32),
           "radius": np.full(nt, np.nan), "year_from": np.zeros(nt, np.int32), "year_to": np.zeros(nt, np.int32)}

    if "postcode" in tiers and exclude != "postcode":
        groups = {}
        for i, key in enumerate(zip(d["pc"], d["grp"])):
            groups.setdefault(key, []).append(i)
        tgroups = {}
        for i, key in enumerate(zip(t["pc"], t["grp"])):
            if key in groups:
                tgroups.setdefault(key, []).append(i)
        for key, ti in tgroups.items():
            di = np.array(groups[key])
            ti = np.array(ti)
            v, w, yr = d["val"][di], d["w"][di], d["year"][di]
            if exclude == "self":  # each target leaves itself out: one row per target
                mask = ti[:, None] != di[None, :]
            else:
                mask = np.ones((len(ti), len(di)), bool)
            n = mask.sum(1)
            ok = n >= IMPUTE_MIN_POSTCODE
            if not ok.any():
                continue
            W = np.where(mask, w[None, :], 0.0)
            est = weighted_median_rows(np.broadcast_to(v, W.shape), W)
            sel = ti[ok]
            out["est"][sel] = est[ok]
            out["tier"][sel] = 1
            out["n"][sel] = n[ok]
            out["year_from"][sel] = np.where(mask, yr[None, :], 9999).min(1)[ok]
            out["year_to"][sel] = np.where(mask, yr[None, :], 0).max(1)[ok]

    for tier_no, by_band in ((2, True), (3, False)):
        if ("band" if by_band else "any") not in tiers:
            continue
        keys = [(g, b) for g in np.unique(d["grp"]) for b in (range(len(SOCIAL_BAND_NAMES)) if by_band else [None])]
        for g, b in keys:
            dsel = (d["grp"] == g) & ((d["band"] == b) if by_band else True)
            tsel = np.isnan(out["est"]) & (t["grp"] == g) & ((t["band"] == b) if by_band else True)
            di, ti = np.where(dsel)[0], np.where(tsel)[0]
            if len(di) == 0 or len(ti) == 0:
                continue
            tree = cKDTree(np.column_stack([d["x"][di], d["y"][di]]))
            pad = 0
            if exclude == "self":
                pad = 1
            elif exclude == "postcode":  # enough extra to skip every donor in the target's own postcode
                pad = min(int(np.unique(d["pc"][di], return_counts=True)[1].max()), 400)
            kq = min(k + pad, len(di))
            for a in range(0, len(ti), 20_000):
                tc = ti[a:a + 20_000]
                dist, idx = tree.query(np.column_stack([t["x"][tc], t["y"][tc]]), k=kq,
                                       distance_upper_bound=IMPUTE_MAX_M)
                dist, idx = dist.reshape(len(tc), kq), idx.reshape(len(tc), kq)
                valid = np.isfinite(dist)
                idx_d = di[np.minimum(idx, len(di) - 1)]  # donor row numbers (clamped where none found)
                if exclude == "self":
                    valid &= idx_d != tc[:, None]
                elif exclude == "postcode":
                    valid &= d["pc"][idx_d] != t["pc"][tc][:, None]
                keep = valid & (np.cumsum(valid, axis=1) <= k)
                n = keep.sum(1)
                ok = n >= IMPUTE_MIN_K
                if not ok.any():
                    continue
                est = weighted_median_rows(d["val"][idx_d], np.where(keep, d["w"][idx_d], 0.0))
                yr = d["year"][idx_d]
                sel = tc[ok]
                out["est"][sel] = est[ok]
                out["tier"][sel] = tier_no
                out["n"][sel] = n[ok]
                out["radius"][sel] = np.where(keep, dist, 0).max(1)[ok]
                out["year_from"][sel] = np.where(keep, yr, 9999).min(1)[ok]
                out["year_to"][sel] = np.where(keep, yr, 0).max(1)[ok]
    return out


@app.function(hide_code=True)
def price_frame(located, shares):
    """`located` homes (from `all_homes` then `locate`) with what the estimates need: x, y (the unspread
    location), type_group (house/flat), social_share and tenure_band (index into SOCIAL_BAND_NAMES, -1 unknown)."""
    df = (
        located
        .with_columns(
            x=pl.coalesce("u_easting", "pc_e"), y=pl.coalesce("u_northing", "pc_n"),
            type_group=pl.when(pl.col("ptype") == "F").then(pl.lit("flat")).otherwise(pl.lit("house")),
        )
        .join(shares, on="pc_key", how="left")
        .with_columns(social_share=pl.when(pl.col("n_known") >= 3).then(pl.col("n_social") / pl.col("n_known")))
        .drop("n_known", "n_social")
    )
    # Postcodes with too few known tenures: the share over the 15 nearest homes with one (within 500 m).
    known = df.filter(pl.col("tenure").is_in(["Owner-occupied", "Private rent", "Social rent"]))
    share = df["social_share"].to_numpy().astype(float)
    todo = np.where(np.isnan(share))[0]
    if known.height and len(todo):
        tree = cKDTree(known.select("x", "y").to_numpy())
        is_social = (known["tenure"] == "Social rent").to_numpy().astype(float)
        kq = min(15, known.height)
        dist, idx = tree.query(df.select("x", "y").to_numpy()[todo], k=kq, distance_upper_bound=500)
        dist, idx = dist.reshape(len(todo), kq), idx.reshape(len(todo), kq)
        ok = np.isfinite(dist)
        vals = np.where(ok, is_social[np.minimum(idx, known.height - 1)], 0.0)
        cnt = ok.sum(1)
        share[todo] = np.where(cnt >= 3, vals.sum(1) / np.maximum(cnt, 1), np.nan)
    band = np.where(np.isnan(share), -1, np.digitize(np.nan_to_num(share), SOCIAL_BANDS))
    return df.with_columns(social_share=pl.Series(share, nan_to_null=True), tenure_band=pl.Series(band))


@app.function(hide_code=True)
def donor_arrays(df, value_col, ref_date):
    """The donors for `estimate_from_donors`: sold homes in `df` (from `price_frame`) with a usable `value_col`
    (adj_price_m2: £100 to £30,000; latest_adj_price: above 0), with their log value, weight and year."""
    ok = pl.col("sold") & pl.col("x").is_not_null() & pl.col(value_col).is_not_null()
    ok = ok & (pl.col(value_col).is_between(100, 30_000) if value_col == "adj_price_m2" else pl.col(value_col) > 0)
    dd = df.filter(ok)
    age = (ref_date - dd["latest_date"]).dt.total_days().to_numpy() / 365.25
    return dd, {
        "x": dd["x"].to_numpy(), "y": dd["y"].to_numpy(), "pc": dd["pc_key"].to_numpy(),
        "grp": dd["type_group"].to_numpy(), "band": dd["tenure_band"].to_numpy(),
        "val": np.log(dd[value_col].cast(pl.Float64).to_numpy()),
        "w": 0.5 ** (np.maximum(age, 0) / IMPUTE_HALF_LIFE),
        "year": dd["latest_date"].dt.year().to_numpy(),
    }


@app.function(hide_code=True)
def target_arrays(df):
    return {"x": df["x"].to_numpy(), "y": df["y"].to_numpy(), "pc": df["pc_key"].to_numpy(),
            "grp": df["type_group"].to_numpy(), "band": df["tenure_band"].to_numpy()}


@app.function(hide_code=True)
def impute_prices(located, shares):
    """Every home in `located` with a value (see *Filling in prices*): price_source, est_value and est_price_m2
    (at today's prices), n_used, used_radius_m, used_from, used_to, plus the columns from `price_frame`."""
    df = price_frame(located, shares).with_row_index("_row")
    ref_date = df.filter(pl.col("sold"))["latest_date"].max() or date.today()
    n = df.height
    est_value = np.full(n, np.nan)
    est_m2 = np.full(n, np.nan)
    source = np.full(n, "none", dtype=object)
    n_used = np.zeros(n, np.int32)
    radius = np.full(n, np.nan)
    y0 = np.zeros(n, np.int32)
    y1 = np.zeros(n, np.int32)

    sold = df["sold"].to_numpy()
    est_value[sold] = df["latest_adj_price"].cast(pl.Float64).to_numpy()[sold]
    est_m2[sold] = df["adj_price_m2"].cast(pl.Float64).fill_null(np.nan).to_numpy()[sold]
    source[sold] = "sale"
    n_used[sold] = 1
    y0[sold] = y1[sold] = df["latest_date"].dt.year().fill_null(0).to_numpy()[sold]

    unsold = df.filter(~pl.col("sold") & pl.col("x").is_not_null())
    names = {1: "postcode", 2: "nearby, same tenure mix", 3: "nearby, any tenure mix"}
    for value_col, targets in (
        ("adj_price_m2", unsold.filter(pl.col("floor_area").is_not_null())),   # £/m², times the floor area
        ("latest_adj_price", unsold.filter(pl.col("floor_area").is_null())),  # no floor area: the price itself
    ):
        if targets.height == 0:
            continue
        _, d = donor_arrays(df, value_col, ref_date)
        if len(d["x"]) == 0:
            continue
        r = estimate_from_donors(target_arrays(targets), d)
        rows = targets["_row"].to_numpy()
        got = ~np.isnan(r["est"])
        rows_got = rows[got]
        if value_col == "adj_price_m2":
            est_m2[rows_got] = np.exp(r["est"][got])
            est_value[rows_got] = est_m2[rows_got] * targets["floor_area"].to_numpy()[got]
        else:
            est_value[rows_got] = np.exp(r["est"][got])
        source[rows_got] = [names[i] for i in r["tier"][got]]
        n_used[rows_got] = r["n"][got]
        radius[rows_got] = r["radius"][got]
        y0[rows_got], y1[rows_got] = r["year_from"][got], r["year_to"][got]

    return df.drop("_row").with_columns(
        price_source=pl.Series(source, dtype=pl.String),
        est_value=pl.Series(est_value, nan_to_null=True),
        est_price_m2=pl.Series(est_m2, nan_to_null=True),
        n_used=pl.Series(n_used),
        used_radius_m=pl.Series(radius, nan_to_null=True),
        used_from=pl.Series(y0),
        used_to=pl.Series(y1),
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Checking the estimates

    `check_imputation` tests the rules on the homes that **did** sell, since those are the only ones whose value
    is known. Each sold home (with a £/m²) is hidden in turn and estimated from the others, in two ways:

    - **Leave one out**: only the home itself is hidden. This is the usual case for a home that hasn't sold
      among homes that have.
    - **Own postcode hidden**: every sale in the home's postcode is hidden, so the postcode rule can't be used.
      This mimics a pocket of homes with no sales of their own, such as the inside of an estate.

    Methods compared, all on log £/m²:

    - **These rules**, as in *Filling in prices*.
    - **10 nearest, any tenure mix**: the 10 nearest sales of the same type, ignoring tenure mix. This is the
      plain "nearest neighbours" approach.
    - **Local authority median**: the weighted median £/m² of the whole local authority, by house or flat. This is
      roughly what a naive area average gives.
    - **Model + nearby adjustment**: a regression of log £/m² on floor area (log), property type, construction
      era and the postcode's social-rent share, plus the median of the 10 nearest sales' residuals (how far each
      sat above or below the model). The regression is fitted once on all the sales, so it has seen the hidden
      sale; the effect is negligible with thousands of sales.

    For each method and tenure-mix band the table gives the **typical error** (the median of the absolute
    difference, as a percentage of the actual value) and the **bias** (the average difference: positive means the
    method over-estimates). **Bias in the 50%-or-more band is the number to watch**: a positive bias there means
    estates are valued too high. Errors over 100% are possible for odd sales, which is why the median is used.

    What the check can't test: the sold homes in mostly social postcodes are mostly Right to Buy resales, probably
    the better homes on those estates. If the homes that never sold are worth less, every method over-estimates
    them by an amount no check on sales can measure.
    """)
    return


@app.function(hide_code=True)
def check_imputation(imp):
    """The check described above, on `imp` (from `impute_prices`). Returns a polars table: one row per
    method and way of hiding, with coverage, typical error and bias overall and by tenure-mix band."""
    ref_date = imp.filter(pl.col("sold"))["latest_date"].max()
    dd, d = donor_arrays(imp, "adj_price_m2", ref_date)
    if len(d["x"]) < 30:
        return None
    actual = d["val"]
    band = d["band"]

    # Model + nearby adjustment: regression on the donors, then the neighbours' residuals.
    by = dd["build_year"].fill_null(1950).to_numpy()
    era = np.digitize(by, [1900, 1930, 1950, 1967, 1983, 1996, 2007])
    share = dd["social_share"].fill_null(np.nan).to_numpy().astype(float)
    ptype = dd["ptype"].fill_null("O").to_numpy()
    X = np.column_stack(
        [np.ones(len(actual)), np.log(dd["floor_area"].fill_null(dd["sale_floor_area"]).fill_null(80).to_numpy()),
         np.nan_to_num(share), np.isnan(share).astype(float)]
        + [(ptype == p).astype(float) for p in "STFO"] + [(era == e).astype(float) for e in range(1, 8)]
    )
    beta, *_ = np.linalg.lstsq(X, actual, rcond=None)
    fitted = X @ beta
    d_res = {**d, "val": actual - fitted}

    # Local authority median by type (weighted), leaving nothing out (one sale barely moves it).
    la = np.full(len(actual), np.nan)
    for g in np.unique(d["grp"]):
        m = d["grp"] == g
        la[m] = weighted_median_rows(actual[m][None, :], d["w"][m][None, :])[0]

    runs = []
    for how, excl in (("leave one out", "self"), ("own postcode hidden", "postcode")):
        runs.append(("These rules", how, estimate_from_donors(d, d, exclude=excl)["est"]))
        runs.append(("10 nearest, any tenure mix", how, estimate_from_donors(d, d, exclude=excl, tiers=("any",))["est"]))
        res = estimate_from_donors(d_res, d_res, exclude=excl, tiers=("any",))["est"]
        runs.append(("Model + nearby adjustment", how, fitted + res))
    runs.append(("Local authority median", "(nothing hidden)", la))

    def pct(x):
        if not np.isfinite(x):
            return ""
        v = round(100 * (np.exp(x) - 1))
        return f"{v:+d}%" if v else "0%"

    rows = []
    for method, how, est in runs:
        err = est - actual
        ok = np.isfinite(err)
        row = {"Method": method, "Hidden": how, "Estimated": f"{ok.mean():.0%}"}
        for label, m in [("All", np.ones(len(actual), bool))] + [
                (f"{name} social", band == i) for i, name in enumerate(SOCIAL_BAND_NAMES)]:
            mm = m & ok
            row[f"{label}: n"] = int(mm.sum())
            row[f"{label}: error"] = pct(np.median(np.abs(err[mm]))).lstrip("+") if mm.any() else ""
            row[f"{label}: bias"] = pct(np.mean(err[mm])) if mm.any() else ""
        rows.append(row)
    return pl.DataFrame(rows)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Drawing the price map

    `prices_map` draws §1b's homes on its own map (`price_view`, made once and updated in place, like §1's) and
    returns the legend.

    - **Colour**: value or £/m² on the same viridis-like log ramp as §1. The ramp is stretched over the 2nd–98th
      percentile of **all** the area's homes with a value (`scale`), not just those shown, so switching estimated
      homes on and off doesn't change what a colour means. Or *how the price was found*: actual sale (blue), same
      postcode (green), nearby sales with the same tenure mix (orange), nearby sales with any tenure mix (dark
      grey), no estimate (light grey).
    - **Rings**: actual sales are drawn with a dark outline (in metres, so it fades out when zoomed out), so
      they stand out from estimates while the colour shows the price.
    - **Details box**: the address, value and £/m² at today's prices, how it was found (for an estimate: how many
      sales, how far away, which years, and the tenure-mix band), floor area, type, tenure, the postcode's
      social-rent share, the sale history for sold homes, and whether the location is exact.
    """)
    return


@app.cell(hide_code=True)
def _():
    _NO_VALUE = (175, 175, 175)  # light grey: no estimate
    SOURCE_COLOURS = {
        "sale": (42, 120, 214), "postcode": (27, 175, 122), "nearby, same tenure mix": (235, 104, 52),
        "nearby, any tenure mix": (95, 95, 95),
    }
    SOURCE_LABELS = {
        "sale": "Actual sale", "postcode": "Estimated: same postcode",
        "nearby, same tenure mix": "Estimated: nearby sales, same tenure mix",
        "nearby, any tenure mix": "Estimated: nearby sales, any tenure mix", "none": "No estimate",
    }


    def prices_map(the_map, imp, ref_label, colour_by="est_value", outline_sales=True, scale=None, refit=True):
        """Draw `imp` (from `impute_prices`, located) on `the_map`, coloured by `colour_by` (est_value,
        est_price_m2 or price_source), and return the legend. `scale`: the values the colour ramp is stretched
        over (default: those drawn). Actual sales get a dark ring if `outline_sales`."""
        n = imp.height

        def money(col):
            return pl.Series([f"£{v:,.0f}" if v is not None else "" for v in imp[col]])

        src = pl.col("price_source")
        estimated = src.is_in(["postcode", "nearby, same tenure mix", "nearby, any tenure mix"])
        years = (pl.when(pl.col("used_from") == pl.col("used_to")).then(pl.col("used_from").cast(pl.String))
                 .otherwise(pl.col("used_from").cast(pl.String) + pl.lit("–") + pl.col("used_to").cast(pl.String)))
        band = pl.col("tenure_band").replace_strict(dict(enumerate(SOCIAL_BAND_NAMES)), default="unknown")
        within = pl.lit(", all within ") + ((pl.col("used_radius_m") / 10).round(0) * 10).cast(pl.Int64).cast(pl.String) + pl.lit(" m")
        how = (
            pl.when(src == "sale").then(
                pl.lit("Actual sale in ") + pl.col("latest_date").dt.year().cast(pl.String) + pl.lit(" (")
                + pl.lit(money("latest_price")) + pl.lit(" as paid), adjusted to today"))
            .when(src == "postcode").then(
                pl.lit("Estimated from the ") + pl.col("n_used").cast(pl.String) + pl.lit(" ") + pl.col("type_group")
                + pl.lit("s sold in ") + pl.col("postcode") + pl.lit(" (") + years + pl.lit(")"))
            .when(src == "nearby, same tenure mix").then(
                pl.lit("Estimated from the ") + pl.col("n_used").cast(pl.String) + pl.lit(" nearest ")
                + pl.col("type_group") + pl.lit(" sales in postcodes with ") + band + pl.lit(" social rent")
                + within + pl.lit(" (") + years + pl.lit(")"))
            .when(src == "nearby, any tenure mix").then(
                pl.lit("Estimated from the ") + pl.col("n_used").cast(pl.String) + pl.lit(" nearest ")
                + pl.col("type_group") + pl.lit(" sales") + within + pl.lit(" (") + years
                + pl.lit("); too few nearby in postcodes with a similar tenure mix"))
            .otherwise(pl.lit("No estimate: fewer than ") + pl.lit(str(IMPUTE_MIN_K)) + pl.lit(" ")
                       + pl.col("type_group") + pl.lit(f" sales within {IMPUTE_MAX_M:,} m"))
            + pl.when(estimated & pl.col("est_price_m2").is_not_null())
            .then(pl.lit(": their weighted median £/m² × this home's floor area"))
            .when(estimated).then(pl.lit(": their weighted median price (no floor area)"))
            .otherwise(pl.lit(""))
        )
        sale_address = pl.concat_str(
            [pl.col("saon").str.to_titlecase(), pl.col("paon").str.to_titlecase(),
             pl.col("street").str.to_titlecase(), pl.col("town").str.to_titlecase(), pl.col("postcode")],
            separator=", ", ignore_nulls=True,
        ).str.replace_all(r"(, ){2,}", ", ").str.replace_all(r"^, |, $", "")
        tbl = imp.select(
            pl.when(pl.col("sold") & pl.col("town").is_not_null()).then(sale_address)
            .otherwise(pl.concat_str([pl.col("epc_address"), pl.col("postcode")], separator=", ", ignore_nulls=True))
            .alias("Address"),
            pl.when(estimated).then(pl.lit("≈ ") + pl.lit(money("est_value"))).otherwise(pl.lit(money("est_value")))
            .alias(f"Value at {ref_label} prices"),
            pl.lit(money("est_price_m2")).alias("£/m²"),
            how.alias("How"),
            pl.when(pl.col("floor_area").is_not_null())
            .then(pl.col("floor_area").round(0).cast(pl.Int64).cast(pl.String) + pl.lit(" m² (latest EPC)"))
            .otherwise(pl.lit("")).alias("Floor area"),
            pl.concat_str([pl.col("property_type"), pl.when(pl.col("property_type").is_in(["Flat", "Maisonette"]))
                           .then(None).otherwise(pl.col("built_form")), pl.col("age_band")],
                          separator=", ", ignore_nulls=True).fill_null(pl.col("type_group")).alias("Home"),
            pl.col("tenure_desc").fill_null("unknown").alias("Tenure"),
            pl.when(pl.col("social_share").is_not_null())
            .then((pl.col("social_share") * 100).round(0).cast(pl.Int64).cast(pl.String) + pl.lit("% social rent (")
                  + band + pl.lit(" band)"))
            .otherwise(pl.lit("unknown")).alias("Postcode tenure mix"),
            pl.col("history").fill_null("").alias(f"Sale history [at {ref_label} prices]"),
            pl.when(pl.col("exact")).then(pl.lit("exact (property ID)"))
            .otherwise(pl.lit("approx. (postcode level)")).alias("Location"),
        )

        if colour_by == "price_source":
            labels = imp["price_source"].to_list()
            colors = np.array([[*SOURCE_COLOURS.get(v, _NO_VALUE), 215 if v in SOURCE_COLOURS else 130] for v in labels],
                              dtype=np.uint8)
            swatch = ('<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                      'background:rgb({},{},{});vertical-align:middle;margin-right:4px"></span>')
            items = [(swatch.format(*SOURCE_COLOURS.get(k, _NO_VALUE)), SOURCE_LABELS[k], labels.count(k))
                     for k in PRICE_SOURCES]
            legend = mo.md('<div style="font-size:0.85em"><b>How the price was found</b><br>'
                           + " &nbsp; ".join(f"{s}{lab}: {c:,} ({c / max(n, 1):.0%})" for s, lab, c in items if c)
                           + "</div>")
        else:
            stops = np.array([[68, 1, 84], [65, 68, 135], [42, 120, 142],
                              [34, 168, 132], [122, 209, 81], [253, 231, 37]], dtype=float)
            vals = imp[colour_by].cast(pl.Float64).fill_null(np.nan).to_numpy() if n else np.array([])
            has = np.isfinite(vals) & (vals > 0)
            ref_vals = np.asarray(scale if scale is not None else vals[has], dtype=float)
            ref_vals = ref_vals[np.isfinite(ref_vals) & (ref_vals > 0)]
            lo, hi = np.percentile(np.log10(ref_vals), [2, 98]) if len(ref_vals) else (0, 1)
            u = np.clip((np.log10(np.where(has, vals, 1)) - lo) / max(hi - lo, 1e-9), 0, 1)
            x = np.linspace(0, 1, len(stops))
            rgb = np.stack([np.interp(u, x, stops[:, k]) for k in range(3)], axis=1)
            colors = np.column_stack([rgb, np.full(len(u), 215)])
            colors[~has] = [*_NO_VALUE, 120]
            colors = colors.astype(np.uint8)
            grad = ", ".join(f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stops)
            name = "Value" if colour_by == "est_value" else "£/m²"
            missing = (f'<div style="font-size:0.85em;margin-top:2px"><span style="display:inline-block;width:10px;'
                       f'height:10px;border-radius:50%;background:rgb(175,175,175);vertical-align:middle"></span> '
                       f'no value: {(~has).mean():.1%} of the homes shown</div>' if n and (~has).any() else "")
            legend = mo.md(f"""
                <div style="max-width:440px">
                <div style="height:12px;border-radius:3px;background:linear-gradient(to right,{grad})"></div>
                <div style="display:flex;justify-content:space-between;font-size:0.85em">
                <span>£{10 ** lo:,.0f}</span><span>{name} at {ref_label} prices (log scale, fixed for the area)</span>
                <span>£{10 ** hi:,.0f}</span></div>
                {missing}
                </div>
                """)

        line = np.zeros((n, 4), dtype=np.uint8)
        if outline_sales and n:
            line[imp["sold"].to_numpy()] = [25, 25, 25, 235]
        gdf = gpd.GeoDataFrame(
            tbl.to_pandas(),
            geometry=shapely.points(imp["lon"].to_numpy(), imp["lat"].to_numpy()),
            crs="EPSG:4326",
        )
        layer = ScatterplotLayer.from_geopandas(
            gdf, get_fill_color=colors,
            stroked=bool(outline_sales), get_line_color=line,
            # rings in metres, so they fade out when zoomed out rather than swamping the colours
            get_line_width=1.0, line_width_units="meters", line_width_max_pixels=2,
            get_radius=5, radius_units="meters", radius_min_pixels=2.5, radius_max_pixels=9,
            pickable=True, auto_highlight=True, highlight_color=[255, 255, 255, 255],
        )
        the_map.layers = (layer,)
        if refit and n:
            x0, x1 = np.percentile(imp["lon"].to_numpy(), [1, 99])
            y0, y1 = np.percentile(imp["lat"].to_numpy(), [1, 99])
            lat_mid = (y0 + y1) / 2
            span = max(x1 - x0, (y1 - y0) / np.cos(np.radians(lat_mid)), 0.002)
            view = {"longitude": float((x0 + x1) / 2), "latitude": float(lat_mid),
                    "zoom": float(np.clip(np.log2(650 * 360 / (512 * span)) - 0.3, 3, 17))}
            the_map.set_view_state(MapViewState(**view))
            the_map.fly_to(**view, duration=800)
        return legend

    return SOURCE_LABELS, prices_map


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Address lookup

    A check on the matching. Type a postcode (and optionally part of an address) to see what the EPC lookup holds
    for it (UPRN, floor area, exact coordinates) and any properties §1 currently has for those UPRNs.
    """)
    return


@app.cell(hide_code=True)
def _():
    postcode_in = mo.ui.text(label="Postcode", placeholder="CB2 1TN")
    address_in = mo.ui.text(label="Address contains", placeholder="12  (optional)")
    mo.hstack([postcode_in, address_in], justify="start")
    return address_in, postcode_in


@app.cell(hide_code=True)
def _(address_in, con, lookups, postcode_in, props):
    mo.stop(not postcode_in.value.strip(), mo.md("Enter a postcode above."))
    mo.stop(not lookups["exact"], mo.md("The EPC lookup hasn't been built yet (see *Load the data*)."))

    _epc_hits = pl.from_arrow(con.sql(
        f"""
        SELECT e.*, u.easting, u.northing
        FROM read_parquet('{EPC_LOOKUP}') e
        LEFT JOIN read_parquet('{OS_UPRN_PARQUET}') u USING (uprn)
        WHERE replace(e.postcode, ' ', '') = replace(upper(?), ' ', '')
          AND upper(e.address1 || ' ' || e.address2 || ' ' || e.address3) LIKE ?
        ORDER BY e.address1, e.lodged DESC
        """,
        params=[postcode_in.value.strip(), f"%{address_in.value.upper().strip()}%"],
    ).to_arrow_table())

    # Properties §1 currently has for these UPRNs
    _sales_hits = props.filter(pl.col("uprn").is_in(_epc_hits["uprn"].to_list())).select(
        "uprn", "postcode", "saon", "paon", "street", "latest_price", "latest_date", "n_sales", "history"
    )

    mo.vstack([
        mo.md(f"**{_epc_hits.height}** EPC addresses found"),
        mo.ui.table(_epc_hits, selection=None),
        mo.md(f"**{_sales_hits.height}** of these properties have sales in §1's current selection"),
        mo.ui.table(_sales_hits, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---

    ## Limitations and licences

    **What §1 gives**: one pin per home, sold since 2008 or in the EPC register, with its tenure, type,
    size and EPC history, and for sold homes its latest sale price and sale history, covering England & Wales:
    at building-level accuracy for homes with a UPRN, and postcode-level for sold homes we can't match to one.

    **What it isn't (yet)**

    - **Not every property is exact.** Those without an EPC, or whose address is written too differently, fall
      back to the postcode centre. Flats match least often.
    - **Repeat sales are grouped by UPRN where we have one, otherwise by address text.** So properties we couldn't
      match to an EPC can still be split across two pins if their address is spelled differently between sales
      (in Cambridge over 2015–25 this affected ~0.1% of properties among the matched ones).
    - **A matched UPRN is the property *as it is on the EPC***, which can differ slightly from how the sale was
      registered (e.g. a house later converted to flats).
    - **Retired postcodes** can't be located at postcode level (<0.5% in the years tested).
    - **Sale prices cover only sales registered with HMLR**, not gifts, right-to-buy discounts, etc.
    - **The EPC register isn't every home.** It covers about 71% of homes in England: well for rented and newer
      homes, poorly for owner-occupied homes that haven't been sold since 2008. Homes with neither a sale since
      2008 nor an EPC don't appear at all.
    - **Tenure is as of the certificate**, which may be years old, and is inferred from why the certificate was
      made for certificates before about 2012. New builds are mostly *unknown*. Tenure shares overstate renting;
      use them to compare areas.
    - **Student halls, HMOs and shared houses** can be one EPC for the whole building or one per room.
    - **Adjusted prices follow the local authority's index**, so faster or slower change within part of a local
      authority isn't captured, and a property that has been extended or renovated since its sale is adjusted as
      if it hadn't changed. The further back the sale, the rougher the estimate. The latest few months of the
      index are provisional and are revised as late sales are registered.
    - **£/m² needs a floor area, so it only covers properties matched to an EPC.** Flats match less often
      (about 90% vs 96%), and sales before October 2008 (when EPCs began) can only use a later certificate,
      which may describe the home after an extension.
    - **EPC floor areas are approximate.** They are internal areas measured by each assessor, not the agent's
      advertised figure, and two certificates for the same home typically differ by 3 to 7% (more than 25% for
      about one detached house in five, partly real changes and partly measurement). Values outside 15 to
      1,000 m² are left out as typing errors.
    - **£/m² falls as homes get bigger.** Small flats have the highest £/m², so an area of studios can look
      "pricier" than one of family houses worth the same. Compare like with like (by property type) or allow
      for size.
    - **Floor area leaves out the land.** A detached house on a large plot has its land value counted as £/m²
      of building, so £/m² runs high where plots are big.
    - **Leasehold flats** with a short lease or high service charges sell for less without being any smaller,
      which lowers their £/m².
    - **Adjusted £/m² assumes small and large homes in a local authority changed in price at the same rate**
      (the index is by property type, not size).

    **Licences.** Price Paid address data may be used for personal/non-commercial use and for displaying
    property-price information (Royal Mail/OS terms); EPC *address* data may only be used for
    energy-efficiency-related purposes or non-commercial research (UPRNs themselves are open). Keep this internal
    unless you've checked those terms. Attribution: *Contains HM Land Registry data © Crown copyright and database
    right 2026. This data is licensed under the Open Government Licence v3.0.* *Contains OS data © Crown copyright
    and database right 2026.* EPC data © Crown copyright, from the MHCLG EPC register. The UK House Price Index is
    published by HM Land Registry with the Office for National Statistics under the same Open Government Licence.
    """)
    return


if __name__ == "__main__":
    app.run()
