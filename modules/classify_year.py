# Stage-3-only pseudo-years whose stage-2 histograms are summed into one set of templates
# (PC guideline: 2025+2026 is one year). Stage-1/2 always run on the component years.
MERGED_YEARS = {
    "2025_2026": ("2025", "2026"),
}


def component_years(year: str) -> tuple:
    """Stage-2 years whose histograms make up `year`; a plain year is its own component."""
    return MERGED_YEARS.get(str(year), (str(year),))


def _run_period(year) -> int:
    """2 or 3, from the leading year ('2018_RERECO', '2022preEE', 2024) or 'run2'/'run3' (any case)."""
    y = str(year).lower()
    if y == "run2" or y.startswith(("2016", "2017", "2018")):
        return 2
    if y == "run3" or y.startswith(("2022", "2023", "2024", "2025", "2026")):
        return 3
    # no default: an unknown year must not silently get Run-3 cuts
    raise ValueError(f"Cannot tell Run 2 from Run 3 for year {year!r}")


def is_run2(year) -> bool:
    return _run_period(year) == 2


def is_run3(year) -> bool:
    return _run_period(year) == 3
