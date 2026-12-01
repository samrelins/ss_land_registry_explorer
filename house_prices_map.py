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
    from pyproj import Transformer

    # Where the data lives: all in data/ next to the notebook (see "Paths, downloads and caching" in the Reference).
    ROOT = Path(mo.notebook_dir() or Path.cwd())
    RAW = ROOT / "data" / "raw"
    PPD_DIR = RAW / "price_paid"  # HMLR yearly sales CSVs
    CODEPOINT_DIR = RAW / "code_point_open"  # OS postcode centres
    OS_UPRN_DIR = RAW / "os_open_uprn"  # OS UPRN coordinates (zip)
    PROCESSED = ROOT / "data" / "processed"  # compact files derived from the raw ones
    EPC_LOOKUP = PROCESSED / "epc_lookup.parquet"  # EPC postcode, address lines, UPRN, floor area
    OS_UPRN_PARQUET = PROCESSED / "os_open_uprn.parquet"  # UPRN -> easting, northing
    EPC_WORK = ROOT / "data" / "tmp" / "epc_build"  # TEMPORARY files while building the EPC lookup
    ENV_FILE = ROOT / ".env"  # holds your EPC_API_TOKEN (git-ignored)

    # HM Land Registry publishes one CSV per year (no header row).
    PPD_URL = "https://price-paid-data.publicdata.landregistry.gov.uk/pp-{year}.csv"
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

    It is built up one analysis at a time. **§1** puts every sale on a map, one pin per property: the base that
    later analyses build on.

    ## How the notebook is laid out

    - **Load the data**, just below: choose which years of sales to load. The first run downloads and prepares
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
    years = mo.ui.range_slider(
        start=1995, stop=date.today().year, step=1, value=(2023, 2025),
        label="Years of sales", show_value=True, full_width=True, debounce=True,
    )
    mo.vstack([
        mo.md(r"""
    ---

    # Load the data

    Pick a range of calendar years. Each year is roughly 0.8 to 1 million sales across England and Wales. Years
    you haven't loaded before are downloaded when you release the slider (about 150 MB each). The current year
    only has the sales registered so far (HM Land Registry publishes a few weeks behind).
    """),
        years,
    ])
    return (years,)


@app.cell(hide_code=True)
def _(load_postcodes, prepare_lookups):
    # The location lookups: downloaded and built once, then reused. They don't depend on the years.
    lookups = prepare_lookups()
    postcodes = load_postcodes(lookups["codepoint"])
    return lookups, postcodes


@app.cell(hide_code=True)
def _(TOKEN_HELP, fetch_price_paid, lookups, years):
    con = load_sales(fetch_price_paid(*years.value))
    _by_year = con.sql(
        "SELECT year(date), count(*), median(price) FROM ppd GROUP BY 1 ORDER BY 1"
    ).fetchall()
    _total = sum(_n for _, _n, _ in _by_year)
    _years_md = "\n".join(f"  - {_y}: {_n:,} sales, median £{_m:,.0f}" for _y, _n, _m in _by_year)
    _parts = [mo.md(
        f"- **{_total:,} sales loaded** (those with a postcode):\n{_years_md}\n"
        f"- Postcode-level locations ready (OS Code-Point Open).\n"
        f"- {lookups['message']}"
    )]
    if not lookups["exact"]:
        _parts.append(mo.accordion({"How to set up exact locations (EPC API token)": TOKEN_HELP}))
    mo.callout(mo.vstack(_parts), kind="success" if lookups["exact"] else "warn")
    return (con,)


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    ---

    # 1. House sales on a map

    **What this does.** Puts one pin on the map for every property sold in the years you loaded, coloured by what
    it last sold for. Hover over a pin to see its address, latest price and year, sale history, property type,
    tenure, floor area, and how precisely it is located.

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
    using the UPRN to recognise the same property where there is one. The hover text says which kind of location
    every pin has. The Reference explains each step, and why these datasets.

    **How to use it.** Set the controls below; the map redraws.

    - **District**: a local authority, or `(ALL ENGLAND & WALES)`. A browser can draw a few hundred thousand pins
      but not millions, so if there are more properties than **Maximum pins**, a random sample is drawn.
    - **Property types**: `D` detached, `S` semi, `T` terraced, `F` flats, `O` other.
    - **Include additional (category B) sales**: off by default. These are less representative of the open market
      (repossessions, sales to companies, buy-to-lets bought with a mortgage, …).
    - **Use exact locations**: match addresses to EPCs as described above. Untick to use postcode centres only.
    - **Spread pins that share a location**: properties on the same spot (a whole postcode centre, or the flats
      in one building) are fanned out a few metres so each keeps its own pin. Untick to see them stacked.

    On the map: **⌘ + scroll** (Ctrl + scroll on Windows, or pinch) to zoom, **drag** to pan. Colour is
    the latest sale price on a log scale (so a £2M house doesn't wash out everything else), stretched over the
    2nd to 98th percentile of the pins shown.

    > **Heads-up on size:** the address matching runs over *every* sale in your selection, not just the pins
    > drawn. A single district is near-instant; `(ALL ENGLAND & WALES)` for 2023–25 takes about 45 s and 8 GB of
    > memory, and more years need proportionally more.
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
def _(con, lookups):
    _districts = [r[0] for r in con.execute(
        "SELECT DISTINCT district FROM ppd WHERE district <> '' ORDER BY 1"
    ).fetchall()]
    district = mo.ui.dropdown(
        options=[ALL_EW] + _districts,
        value="CAMBRIDGE" if "CAMBRIDGE" in _districts else _districts[0],
        label="District", searchable=True,
    )
    ptypes = mo.ui.multiselect(
        options={"Detached": "D", "Semi-detached": "S", "Terraced": "T",
                 "Flat / maisonette": "F", "Other": "O"},
        value=["Detached", "Semi-detached", "Terraced", "Flat / maisonette"],
        label="Property types",
    )
    include_b = mo.ui.checkbox(value=False, label="Include additional (category B) sales")
    use_exact = mo.ui.checkbox(
        value=lookups["exact"], disabled=not lookups["exact"],
        label="Use exact locations (EPC → UPRN match)",
    )
    spread = mo.ui.checkbox(value=True, label="Spread pins that share a location")
    max_pins = mo.ui.slider(
        start=10_000, stop=1_000_000, step=10_000, value=200_000,
        label="Maximum pins", show_value=True, debounce=True,
    )
    mo.vstack([
        district, ptypes,
        mo.hstack([include_b, use_exact, spread], justify="start"),
        max_pins,
    ])
    return district, include_b, max_pins, ptypes, spread, use_exact


@app.cell(hide_code=True)
def _(
    con,
    district,
    include_b,
    lookups,
    match_uprns,
    ptypes,
    selection_filter,
    use_exact,
):
    # Match addresses and group sales into properties. Kept apart from the map cell so that changing the
    # pin count or spreading doesn't redo the matching.
    _where = selection_filter(district.value, ptypes.value, include_b.value)
    with mo.status.spinner(title="Matching addresses and grouping sales into properties…"):
        match_stats = match_uprns(con, _where, exact=bool(use_exact.value and lookups["exact"]))
        props = properties(con, _where)
    return match_stats, props


@app.cell(hide_code=True)
def _(match_stats, max_pins, postcodes, price_map, props, spread):
    _sampled = props.height > max_pins.value
    _drawn = props.sample(max_pins.value, seed=0) if _sampled else props
    _located, _n = locate(_drawn, postcodes, spread=spread.value)
    _legend, _map = price_map(_located)

    # Headline numbers, all as shares of the pins on the map. "Matched to an EPC" and "exact location" are the
    # same set: a property is exact exactly when its sale address matched an EPC (and OS could place the UPRN).
    _pins = max(_located.height, 1)
    _floor = int(_located["floor_area"].is_not_null().sum()) if _located.height else 0
    _stats = mo.hstack([
        mo.stat(f"{_located.height:,}", label="Pins on the map",
                caption=f"random sample of {props.height:,} properties" if _sampled else "every property selected"),
        mo.stat(f"{_n['exact'] / _pins:.1%}", label="Matched to an EPC",
                caption="exact location" if match_stats["exact"] else "exact locations off"),
        mo.stat(f"{_floor / _pins:.1%}", label="With EPC floor area"),
        mo.stat(f"{_n['postcode'] / _pins:.1%}", label="Postcode-level location",
                caption=f"{_n['none'] / max(_drawn.height, 1):.1%} more had no location (not shown)" if _n["none"] else None),
    ], justify="start", gap=2)
    mo.vstack([_stats, _legend, _map])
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
    | Paths, downloads and caching | `download`, `md5sum`, `fetch_os_product`, `fetch_price_paid` | Load the data |
    | EPC lookup | `build_epc_lookup`, `condense_csv` (the columns kept), `read_epc_token` | Load the data |
    | OS lookups | `ensure_os_uprn`, `load_postcodes`, `prepare_lookups` | Load the data |
    | Loading the sales | `load_sales` | Load the data, §1 |
    | Address matching | `selection_filter`, `match_uprns` | §1 |
    | One row per property | `properties` | §1 |
    | Coordinates and spreading | `locate` | §1 |
    | Map rules | `new_map`: how every map behaves (zoom, no rotate, hover box) | every map |
    | Drawing the map | `price_map` | §1 |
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

    return fetch_os_product, fetch_price_paid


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
    2. unpacks each year and `condense_csv` keeps just **postcode, address lines, UPRN and floor area** (the
       latest certificate's), throwing the rest away;
    3. merges the years into `data/processed/epc_lookup.parquet`, a few hundred MB instead of ~98 GB, and deletes
       everything else.

    It takes a few minutes (mostly download time) and is never repeated. While it runs, the only files on disk are
    in **`data/tmp/epc_build/`**: at most one year's CSV (≤ 2 GB) plus the small finished yearly files. The folder
    is **deleted when the build finishes**. If the build fails or is interrupted, re-running the notebook resumes
    from the last finished year. (If the process is killed outright, a half-downloaded CSV can be left in that
    folder; the next run overwrites it, and the folder is deleted once the build completes.)

    How the bulk file is read: a zip has its table of contents at the end, so with HTTP "range" requests
    (`_RangeFile`) we can list its files and download just the ones we want. The API's download links expire
    after ~30 seconds, so a fresh one is requested whenever the current one is getting old.

    **To keep more EPC columns** (rooms, age band, …), add them to `condense_csv` and to the merge in
    `build_epc_lookup`, then delete `data/processed/epc_lookup.parquet` to rebuild it.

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
        """One year of certificates -> Parquet with just the columns we keep (one row per
        distinct address + UPRN, carrying the latest floor area and lodgement date)."""
        duckdb.connect().execute(
            f"""
            COPY (
                SELECT postcode, address1, address2, address3, uprn,
                       arg_max(floor_area, lodged) FILTER (WHERE floor_area > 0) AS floor_area,
                       max(lodged) AS lodged
                FROM (
                    SELECT upper(trim(coalesce(postcode, '')))  AS postcode,
                           trim(coalesce(address1, ''))         AS address1,
                           trim(coalesce(address2, ''))         AS address2,
                           trim(coalesce(address3, ''))         AS address3,
                           TRY_CAST(uprn AS BIGINT)             AS uprn,
                           TRY_CAST(total_floor_area AS DOUBLE) AS floor_area,
                           TRY_CAST(lodgement_date AS DATE)     AS lodged
                    FROM read_csv('{csv_path}', all_varchar = true, ignore_errors = true,
                                  quote = '"', escape = '"')
                )
                WHERE uprn IS NOT NULL AND postcode <> ''
                GROUP BY postcode, address1, address2, address3, uprn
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


    def build_epc_lookup(token):
        """The one-off build of EPC_LOOKUP (see above). Returns None on success, else a message saying what went wrong."""
        parts = EPC_WORK / "parts"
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
            # Merge the yearly files: one row per distinct address + UPRN, latest floor area wins.
            EPC_LOOKUP.parent.mkdir(parents=True, exist_ok=True)
            tmp = EPC_LOOKUP.with_suffix(".parquet.part")
            duckdb.connect().execute(
                f"""
                COPY (
                    SELECT postcode, address1, address2, address3, uprn,
                           arg_max(floor_area, lodged) FILTER (WHERE floor_area IS NOT NULL) AS floor_area,
                           max(lodged) AS lodged
                    FROM read_parquet('{parts}/*.parquet')
                    GROUP BY postcode, address1, address2, address3, uprn
                ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
                """
            )
            tmp.replace(EPC_LOOKUP)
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
      postcode in Great Britain. It is read straight out of its zip. Postcodes with positional quality `90` (no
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


    def load_postcodes(codepoint_zip):
        """Code-Point Open as a table: pc_key (postcode without spaces), easting, northing."""
        cols = ["pc", "pq", "easting", "northing", "cy", "rh", "lh", "cc", "dc", "wc"]  # we only need the first four
        frames = []
        with zipfile.ZipFile(codepoint_zip) as z:
            for name in z.namelist():
                if name.startswith("Data/CSV/") and name.endswith(".csv"):
                    frames.append(
                        pl.read_csv(
                            io.BytesIO(z.read(name)), has_header=False, new_columns=cols,
                            schema_overrides={"pc": pl.String, "pq": pl.Int32,
                                              "easting": pl.Float64, "northing": pl.Float64},
                        ).select("pc", "pq", "easting", "northing")
                    )
        return (
            pl.concat(frames)
            .filter(pl.col("pq") != 90)
            .with_columns(pc_key=pl.col("pc").str.replace_all(" ", "").str.to_uppercase())
            .select("pc_key", "easting", "northing")
            .unique("pc_key")
        )


    def prepare_lookups():
        """Everything the location steps need, built if missing: {"codepoint", "exact", "message"}."""
        codepoint = fetch_os_product(CODEPOINT_META_URL, CODEPOINT_FILE_URL,
                                     CODEPOINT_DIR / "codepo_gb.zip", "Code-Point Open")
        problem = None
        if not EPC_LOOKUP.exists():
            token = read_epc_token()
            problem = build_epc_lookup(token) if token else (
                "No EPC lookup yet, and no API token to build it with, so **every pin will be postcode-level**.")
        ensure_os_uprn()
        epc_ready = EPC_LOOKUP.exists()
        if epc_ready:
            n, u = duckdb.connect().sql(
                f"SELECT count(*), count(DISTINCT uprn) FROM '{EPC_LOOKUP}'").fetchall()[0]
            message = (f"Exact locations ready: EPC lookup of {n:,} addresses covering {u:,} properties "
                       f"({EPC_LOOKUP.stat().st_size / 1e6:,.0f} MB), and OS Open UPRN.")
        else:
            message = problem or "No EPC lookup available, so every pin will be postcode-level."
        return {"codepoint": codepoint, "exact": epc_ready and OS_UPRN_PARQUET.exists(), "message": message}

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
    """A DuckDB connection with a `ppd` view over the given Price Paid CSVs."""
    con = duckdb.connect()
    # DuckDB can't take bind parameters in CREATE VIEW, so write the (local) file list in as a literal.
    files = ", ".join("'" + str(p).replace("'", "''") + "'" for p in ppd_files)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW ppd AS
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

    ## Address matching

    `selection_filter` turns §1's controls (district, property types, category B) into a SQL filter on `ppd`,
    which the matching and grouping steps share.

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

    The result is two temporary tables in DuckDB, which `properties` reads:

    - `addr_match(pc_key, paon, saon, street, uprn, match_tier)`: one row per matched sale address;
    - `uprn_info(uprn, match_tier, easting, northing, floor_area)`: one row per matched property, with its OS Open
      UPRN coordinate and the floor area from its latest certificate.

    Only UPRNs that OS Open UPRN can place are kept. With exact locations off, both tables are left empty.
    How reliable this is: see *How accurate are the pins?* in §1.
    """)
    return


@app.cell(hide_code=True)
def _():
    def selection_filter(district, ptypes, include_b):
        """SQL WHERE clause on `ppd` for §1's selection."""
        types = ", ".join(f"'{t}'" for t in (ptypes or ["D", "S", "T", "F"]))
        where = [f"ptype IN ({types})"]
        if district != ALL_EW:
            where.append("district = '" + district.replace("'", "''") + "'")
        if not include_b:
            where.append("category = 'A'")
        return " AND ".join(where)


    def match_uprns(con, where, exact):
        """Fill the addr_match and uprn_info tables (see above) for the sales matching `where`.

        Returns {"exact", "n_addr" (distinct sale addresses), "n_matched", "tiers" ({tier: count})}."""
        n_addr = con.sql(
            f"SELECT count(*) FROM (SELECT DISTINCT pc_key, paon, saon, street FROM ppd WHERE {where})"
        ).fetchall()[0][0]
        con.execute("""CREATE OR REPLACE TEMP TABLE addr_match (
            pc_key VARCHAR, paon VARCHAR, saon VARCHAR, street VARCHAR, uprn BIGINT, match_tier INTEGER)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE uprn_info (
            uprn BIGINT, match_tier INTEGER, easting DOUBLE, northing DOUBLE, floor_area DOUBLE)""")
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
            # EPC addresses, only for the postcodes we need, in three "readings" (tiers).
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE epc_keys AS
                WITH e AS (
                    SELECT replace(postcode, ' ', '') AS pc, uprn, address1, address2, address3
                    FROM read_parquet('{EPC_LOOKUP}')
                    WHERE replace(postcode, ' ', '') IN (SELECT pc_key FROM drawn_keys)
                )
                SELECT DISTINCT pc, k, uprn, tier FROM (
                    SELECT pc, uprn, norm_addr(address1 || ' ' || address2 || ' ' || address3) AS k, 1 AS tier FROM e
                    UNION ALL SELECT pc, uprn, norm_addr(address1 || ' ' || address2), 2 FROM e
                    UNION ALL SELECT pc, uprn, norm_addr(address1), 3 FROM e
                ) WHERE k <> ''
            """)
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
            # Coordinates (OS Open UPRN) and floor area (latest certificate) for each matched UPRN.
            con.execute(f"""
                INSERT INTO uprn_info
                WITH fa AS (
                    SELECT uprn, arg_max(floor_area, lodged) FILTER (WHERE floor_area IS NOT NULL) AS floor_area
                    FROM read_parquet('{EPC_LOOKUP}')
                    WHERE uprn IN (SELECT uprn FROM best)
                    GROUP BY uprn
                )
                SELECT b.uprn, min(b.match_tier)::INTEGER, any_value(u.easting), any_value(u.northing),
                       any_value(fa.floor_area)
                FROM best b
                JOIN read_parquet('{OS_UPRN_PARQUET}') u ON u.uprn = b.uprn
                LEFT JOIN fa ON fa.uprn = b.uprn
                GROUP BY b.uprn
            """)
            con.execute("""
                INSERT INTO addr_match
                SELECT pc_key, paon, saon, street, uprn, match_tier::INTEGER FROM best
                WHERE uprn IN (SELECT uprn FROM uprn_info)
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

    - the **latest** sale price and date (what the pin shows);
    - the number of sales in the years loaded;
    - a short **sale history** string, e.g. `2019: £250,000 → 2024: £310,000`;
    - the UPRN, its coordinate and floor area from `uprn_info`, where it was matched.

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
                   max(date)                    AS latest_date,
                   count(*)                     AS n_sales,
                   string_agg(
                       strftime(date, '%Y') || ': £' || format('{{:,}}', price),
                       ' → ' ORDER BY date
                   )                            AS history
            FROM s GROUP BY prop_key
        )
        SELECT g.*, u.match_tier, u.easting AS u_easting, u.northing AS u_northing, u.floor_area
        FROM g LEFT JOIN uprn_info u ON u.uprn = g.uprn
        """
    ).to_arrow_table())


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
    3. **No side panel on click.** Clicking a point does nothing; hover shows its details.
    4. **The hover box stays inside the map.** Near the right or bottom edge it opens to the left of or above the
       cursor instead of running off the map.

    lonboard has no settings for 1, 2 and 4, so `new_map` uses a small subclass of its `Map` (`_RuledMap`). Its
    browser code is lonboard's own, plus a few lines (`_MAP_RULES_JS`) that run on each map once it is drawn: they
    stop plain scrolls and right/Ctrl-drags from reaching the map, and move the hover box back
    inside the map whenever it would spill over. If a lonboard upgrade changes its code so the rules can't be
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
      new MutationObserver((records) => {
        for (const r of records) {
          const c = r.target.classList;  // deck.gl's tooltip; lonboard renames it "lonboard-tooltip"
          if (c && (c.contains("deck-tooltip") || c.contains("lonboard-tooltip"))) placeTooltip(r.target);
        }
      }).observe(el, { subtree: true, attributes: true, attributeFilter: ["style"] });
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
        panel, hover box kept inside the map. Use this for every map in the notebook."""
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

    `price_map` returns a legend and a [lonboard](https://developmentseed.org/lonboard/) map of the located
    properties.

    - **Hover text.** lonboard's tooltip shows every column of the table, labelled by its column name, so the
      properties are turned into readable columns first: address, latest sale price, year of sale, property type,
      tenure, new build, sales in the loaded years, sale history, floor area (from the EPC) and whether the
      location is exact.
    - **Colour.** A viridis-like ramp over log₁₀(latest price), clipped to the 2nd–98th percentile of the pins
      shown, so a few very expensive homes don't wash out everything else.
    - **Starting view.** Zoomed to where most of the pins are. A handful of rows in the raw data have a postcode
      far from the rest of their district, so it fits the 1st–99th percentile box rather than the full extent (the
      stray pins are still there if you zoom out).
    """)
    return


@app.cell(hide_code=True)
def _(new_map):
    def price_map(located):
        """(legend, map) for the located properties."""
        type_names = {"D": "Detached", "S": "Semi-detached", "T": "Terraced",
                      "F": "Flat/maisonette", "O": "Other"}
        tenure_names = {"F": "Freehold", "L": "Leasehold"}

        # Human-readable columns: lonboard's hover tooltip shows every column, labelled by its name.
        t = located.with_columns(
            address=pl.concat_str(
                [pl.col("saon").str.to_titlecase(), pl.col("paon").str.to_titlecase(),
                 pl.col("street").str.to_titlecase(), pl.col("town").str.to_titlecase(),
                 pl.col("postcode")],
                separator=", ", ignore_nulls=True,
            ).str.replace_all(r"(, ){2,}", ", ").str.replace_all(r"^, |, $", ""),
        )
        tbl = t.select(
            pl.col("address").alias("Address"),
            pl.Series("Latest sale price", [f"£{p:,}" for p in t["latest_price"]]),
            pl.col("latest_date").dt.year().cast(pl.String).alias("Year of sale"),
            pl.col("ptype").replace_strict(type_names, default="Other").alias("Property type"),
            pl.col("tenure").replace_strict(tenure_names, default="").alias("Tenure"),
            pl.when(pl.col("new_build") == "Y").then(pl.lit("Yes")).otherwise(pl.lit("No")).alias("New build"),
            pl.col("n_sales").alias("Sales in loaded years"),
            pl.col("history").alias("Sale history"),
            pl.when(pl.col("floor_area").is_not_null())
            .then(pl.col("floor_area").round(0).cast(pl.Int64).cast(pl.String) + pl.lit(" m²"))
            .otherwise(pl.lit("n/a")).alias("Floor area (from EPC)"),
            pl.when(pl.col("exact")).then(pl.lit("exact (matched to property ID)"))
            .otherwise(pl.lit("approx. (postcode level)")).alias("Location"),
        )

        # Colour ramp (viridis-like): log price, clipped to p2..p98.
        stops = np.array([[68, 1, 84], [65, 68, 135], [42, 120, 142],
                          [34, 168, 132], [122, 209, 81], [253, 231, 37]], dtype=float)
        logp = np.log10(located["latest_price"].to_numpy().astype(float))
        lo, hi = np.percentile(logp, [2, 98]) if len(logp) else (0, 1)
        u = np.clip((logp - lo) / max(hi - lo, 1e-9), 0, 1)
        x = np.linspace(0, 1, len(stops))
        rgb = np.stack([np.interp(u, x, stops[:, k]) for k in range(3)], axis=1)
        colors = np.column_stack([rgb, np.full(len(u), 210)]).astype(np.uint8)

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
        # Start zoomed to the 1st-99th percentile box of the pins (see above).
        view = None
        if located.height:
            x0, x1 = np.percentile(located["lon"].to_numpy(), [1, 99])
            y0, y1 = np.percentile(located["lat"].to_numpy(), [1, 99])
            lat_mid = (y0 + y1) / 2
            span = max(x1 - x0, (y1 - y0) / np.cos(np.radians(lat_mid)), 0.002)
            view = {
                "longitude": float((x0 + x1) / 2),
                "latitude": float(lat_mid),
                "zoom": float(np.clip(np.log2(650 * 360 / (512 * span)) - 0.3, 3, 17)),
            }
        the_map = new_map(layer, view_state=view)

        # A simple legend matching the colour ramp.
        grad = ", ".join(f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stops)
        legend = mo.md(
            f"""
            <div style="max-width:420px">
            <div style="height:12px;border-radius:3px;background:linear-gradient(to right,{grad})"></div>
            <div style="display:flex;justify-content:space-between;font-size:0.85em">
            <span>£{10 ** lo:,.0f}</span><span>latest sale price</span><span>£{10 ** hi:,.0f}</span></div></div>
            """
        )
        return legend, the_map

    return (price_map,)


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
        SELECT e.postcode, e.address1, e.address2, e.address3, e.uprn,
               e.floor_area, e.lodged, u.easting, u.northing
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

    **What §1 gives**: one pin per property, with its latest sale price and year, plus its sale history within the
    years loaded, covering England & Wales: at building-level accuracy for the properties we can match to an EPC,
    and postcode-level for the rest.

    **What it isn't (yet)**

    - **Not every property is exact.** Those without an EPC, or whose address is written too differently, fall
      back to the postcode centre. Flats match least often.
    - **Repeat sales are grouped by UPRN where we have one, otherwise by address text.** So properties we couldn't
      match to an EPC can still be split across two pins if their address is spelled differently between sales
      (in Cambridge over 2015–25 this affected ~0.1% of properties among the matched ones).
    - **A matched UPRN is the property *as it is on the EPC***, which can differ slightly from how the sale was
      registered (e.g. a house later converted to flats).
    - **Retired postcodes** can't be located at postcode level (<0.5% in the years tested).
    - **Sale prices are nominal** (not inflation-adjusted) and cover only sales registered with HMLR, not gifts,
      right-to-buy discounts, etc.

    **Licences.** Price Paid address data may be used for personal/non-commercial use and for displaying
    property-price information (Royal Mail/OS terms); EPC *address* data may only be used for
    energy-efficiency-related purposes or non-commercial research (UPRNs themselves are open). Keep this internal
    unless you've checked those terms. Attribution: *Contains HM Land Registry data © Crown copyright and database
    right 2026. This data is licensed under the Open Government Licence v3.0.* *Contains OS data © Crown copyright
    and database right 2026.* EPC data © Crown copyright, from the MHCLG EPC register.
    """)
    return


if __name__ == "__main__":
    app.run()
