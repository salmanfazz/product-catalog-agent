"""Characterization tests for the starter kit's CatalogService and data.

Each test pins what the code and data ACTUALLY do today, including the faulty
behaviour. A passing test here is evidence of a defect, not a guarantee of
correct behaviour. Nothing here edits catalog/service.py or data/products.json;
every test builds its own CatalogService so a mutation cannot leak.
"""

import inspect
import json
import re

import pytest

from catalog import CatalogService, ProductNotFound

PRODUCT_FIELDS = [
    "id", "code", "name", "category", "description",
    "price", "currency", "uom", "stock",
]

TEN_CATEGORIES = [
    "Adhesives & Sealants",
    "Cables & Wiring",
    "Circuit Protection",
    "Electrical",
    "Electricals",
    "Fasteners",
    "Hand Tools",
    "Plumbing",
    "Power Tools",
    "Safety Equipment",
]

README_UOMS = {"PCS", "MTR", "BOX", "SET", "ROL", "PRS"}


@pytest.fixture
def svc():
    return CatalogService()


@pytest.fixture
def legacy():
    return CatalogService(page_mode="legacy")


def ids(rows):
    return [r["id"] for r in rows]


# -- service defects ------------------------------------------------------


def test_category_filter_is_ignored(svc):
    everything = svc.search("cable", limit=50)
    assert len(everything) == 13
    # A category with no cable products, and one that does not exist at all,
    # return exactly what the unfiltered search returns.
    assert svc.search("cable", category="Fasteners", limit=50) == everything
    assert svc.search("cable", category="No Such Category", limit=50) == everything
    # The default limit hides the same thing.
    assert svc.search("cable") == svc.search("cable", category="Fasteners")
    # Hits really do come from outside the requested category.
    assert {r["category"] for r in svc.search("cable", category="Fasteners")} != {"Fasteners"}


def test_legacy_paging_drops_unaligned_offset(legacy):
    assert len(legacy.search("bolt", limit=50)) == 5
    page0 = legacy.search("bolt", limit=3, offset=0)
    assert ids(page0) == ["P-0001", "P-0002", "P-0003"]
    # offset 1 and 2 are not multiples of limit: they silently collapse to page 0.
    assert legacy.search("bolt", limit=3, offset=2) == page0
    assert legacy.search("bolt", limit=3, offset=1) == page0
    # A multiple of limit does page correctly, so the fault is only visible
    # for unaligned offsets.
    assert ids(legacy.search("bolt", limit=3, offset=3)) == ["P-0007", "P-0009"]


def test_legacy_paging_past_end_repeats_last_page(legacy, svc):
    last_page = legacy.search("bolt", limit=3, offset=3)
    assert ids(last_page) == ["P-0007", "P-0009"]
    assert legacy.search("bolt", limit=3, offset=1000) == last_page
    # Strict mode answers the same request with an empty page.
    assert svc.search("bolt", limit=3, offset=1000) == []


def test_rows_are_shared_references(svc):
    row = svc.get_product("P-0001")
    original = row["price"]
    assert original == 1.85
    try:
        row["price"] = 999.0
        assert svc.get_product("P-0001")["price"] == 999.0
        assert svc.get_product("P-0001") is row
        assert svc.all_products()[0] is row
        assert svc.search("hex bolt")[0] is row
    finally:
        row["price"] = original
    assert svc.get_product("P-0001")["price"] == original
    # A fresh instance re-reads the file, so nothing leaks between tests
    # and the data file itself is never written.
    assert CatalogService().get_product("P-0001")["price"] == original
    assert CatalogService().get_product("P-0001") is not row


def test_search_async_is_blocking_wrapper(svc):
    source = inspect.getsource(CatalogService.search_async)
    assert inspect.iscoroutinefunction(CatalogService.search_async)
    assert "await asyncio.sleep(0)" in source
    assert "return self.search(" in source
    # No thread or executor offload: the sync search runs on the event loop.
    assert "to_thread" not in source
    assert "run_in_executor" not in source
    lines = [ln.strip() for ln in source.splitlines()]
    assert lines.index("await asyncio.sleep(0)") < next(
        i for i, ln in enumerate(lines) if ln.startswith("return self.search(")
    )


# -- data facts -----------------------------------------------------------


def test_one_row_exceeds_2000_chars(svc):
    long_rows = {r["id"]: len(json.dumps(r)) for r in svc.all_products()
                 if len(json.dumps(r)) > 2000}
    assert list(long_rows) == ["P-0061"]
    assert long_rows["P-0061"] == 3808
    assert len(svc.get_product("P-0061")["description"]) == 3635
    # Every other row is small.
    others = [len(json.dumps(r)) for r in svc.all_products() if r["id"] != "P-0061"]
    assert max(others) < 400


def test_null_price_ids(svc):
    assert {r["id"] for r in svc.all_products() if r["price"] is None} == {"P-0053", "0090012"}


def test_null_stock_ids(svc):
    assert {r["id"] for r in svc.all_products() if r["stock"] is None} == {"P-0008"}


def test_nonstandard_ids_exist(svc):
    odd = [r["id"] for r in svc.all_products() if not re.fullmatch(r"P-\d{4}", r["id"])]
    assert odd == ["0090012", "0090013"]
    assert svc.get_product("0090013")["code"] == "LGC-ENCL-IP65"
    assert svc.get_product("0090012")["code"] == "LGC-BUSBAR-100"
    # They are the last two rows in the file.
    assert ids(svc.all_products())[-2:] == ["0090012", "0090013"]


def test_torqmax_is_stub_vs_real(svc):
    stub = svc.get_product("P-0042")
    real = svc.get_product("P-0043")
    assert stub["name"] == "TORQMAX"
    assert stub["code"] == "HT-TQW-BRAND"
    assert "No specification recorded" in stub["description"]
    assert real["code"] == "TORQMAX"
    assert real["name"] == "Torque Wrench 1/2 inch Drive 40-210Nm"
    # Same price and stock: two rows that look like one product.
    assert (stub["price"], stub["stock"]) == (real["price"], real["stock"]) == (265.0, 40)
    # A search for the brand returns both, stub first.
    assert ids(svc.search("torqmax")) == ["P-0042", "P-0043"]


def test_p0055_name_and_code_are_swapped(svc):
    row = svc.get_product("P-0055")
    # The name holds a code-like string and the code holds the product's name.
    assert row["name"] == "WD-40/400ML"
    assert row["code"] == "Multi Purpose Lubricant Spray"
    assert row["description"].startswith("Penetrating lubricant")
    # It is the only code with a space inside it.
    assert [r["id"] for r in svc.all_products() if " " in r["code"].strip()] == ["P-0055"]


# -- exploratory-pass invariants -----------------------------------------


def test_all_rows_have_exactly_the_readme_fields(svc):
    rows = svc.all_products()
    assert len(rows) == 63
    for r in rows:
        assert list(r) == PRODUCT_FIELDS


def test_ten_categories(svc):
    cats = svc.list_categories()
    assert len(cats) == 10
    assert cats == TEN_CATEGORIES


def test_electrical_and_electricals_are_distinct_categories(svc):
    # The starter README (docs/STARTER_README.md) says "10 categories"; two of them are the same trade category
    # spelt two ways, so a category filter on one silently misses the other.
    by_cat = {}
    for r in svc.all_products():
        by_cat.setdefault(r["category"], []).append(r["id"])
    assert by_cat["Electrical"] == ["P-0030", "P-0031", "P-0032", "P-0033", "0090012"]
    assert by_cat["Electricals"] == ["P-0034", "P-0035", "P-0036", "0090013"]


def test_ids_and_codes_unique(svc):
    rows = svc.all_products()
    assert len({r["id"] for r in rows}) == 63
    assert len({r["code"] for r in rows}) == 63


def test_codes_colliding_when_case_folded(svc):
    folded = {}
    for r in svc.all_products():
        folded.setdefault(r["code"].strip().lower(), []).append(r["id"])
    assert {k: v for k, v in folded.items() if len(v) > 1} == {"sw-2g-13a": ["P-0030", "P-0031"]}
    assert svc.get_product("P-0030")["code"] == "SW-2G-13A"
    assert svc.get_product("P-0031")["code"] == "sw-2g-13a"


def test_duplicate_display_name(svc):
    names = {}
    for r in svc.all_products():
        names.setdefault(r["name"], []).append(r["id"])
    assert {k: v for k, v in names.items() if len(v) > 1} == {"Cable Gland PG16": ["P-0017", "P-0018"]}
    assert svc.get_product("P-0017")["code"] == "CBL-GLD-PG16"
    assert svc.get_product("P-0018")["code"] == "CBL-GLD-PG16-BR"


def test_code_whitespace_and_non_ascii_oddities(svc):
    rows = svc.all_products()
    assert [r["id"] for r in rows if r["code"] != r["code"].strip()] == ["P-0011"]
    assert svc.get_product("P-0011")["code"] == "CBL-PVC-25 "
    assert [r["id"] for r in rows if not r["code"].isascii()] == ["P-0024"]
    assert svc.get_product("P-0024")["code"] == "MCB–63A–C"  # en dashes
    # Nothing else string-valued has stray leading/trailing whitespace or is empty.
    stray = [(r["id"], k) for r in rows for k, v in r.items()
             if isinstance(v, str) and (v == "" or v != v.strip())]
    assert stray == [("P-0011", "code"), ("P-0061", "description")]


def test_near_duplicate_mcbs_only_one_code_is_typeable(svc):
    # P-0023 and P-0024 are both single pole 63 amp 6kA breakers. P-0023's code
    # is plain ASCII; P-0024's is the same code spelt with en dashes, which a
    # normal keyboard does not type. Typed with ASCII hyphens, the query is
    # P-0023's own code, so P-0023 rightly ranks first; only the en-dash
    # spelling ranks P-0024 first.
    p23, p24 = svc.get_product("P-0023"), svc.get_product("P-0024")
    assert p23["code"] == "MCB-63A-C" and p23["code"].isascii()
    assert p24["code"] == "MCB\u201363A\u2013C"
    assert p24["code"].replace("\u2013", "-") == p23["code"]
    for row in (p23, p24):
        assert row["name"].startswith("MCB 63A")
        assert row["description"].startswith("Single pole miniature circuit breaker, 63 amp")
        assert "6kA" in row["description"]
    assert ids(svc.search("MCB-63A-C"))[:2] == ["P-0023", "P-0024"]
    assert ids(svc.search("MCB\u201363A\u2013C"))[:2] == ["P-0024", "P-0023"]


def test_price_and_stock_types_and_signs(svc):
    for r in svc.all_products():
        for field in ("price", "stock"):
            v = r[field]
            assert v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)), (r["id"], field, v)
            assert v is None or v >= 0, (r["id"], field, v)
    prices = [r["price"] for r in svc.all_products() if r["price"] is not None]
    assert (min(prices), max(prices)) == (0.05, 620.0)
    assert {type(r["price"]).__name__ for r in svc.all_products()} == {"float", "NoneType"}
    assert {type(r["stock"]).__name__ for r in svc.all_products()} == {"int", "NoneType"}


def test_zero_stock_is_distinct_from_null_stock(svc):
    zero = [r["id"] for r in svc.all_products() if r["stock"] == 0]
    assert zero == ["P-0028"]
    assert svc.get_product("P-0008")["stock"] is None


def test_currency_and_uom_sets(svc):
    rows = svc.all_products()
    assert {r["currency"] for r in rows} == {"MYR"}
    uoms = {r["uom"] for r in rows}
    assert uoms == {"PCS", "MTR", "SET", "BOX", "PRS", "ROL"}
    assert uoms <= README_UOMS


def test_strict_paging_is_plain_slice(svc):
    full = svc.search("bolt", limit=50)
    assert len(full) == 5
    for limit in range(1, 11):
        for offset in range(0, 8):
            assert svc.search("bolt", limit=limit, offset=offset) == full[offset:offset + limit]
    assert svc.search("bolt", limit=0) == []


def test_legacy_paging_aligned_offsets_match_strict(svc, legacy):
    # Contrast for the legacy defects: with offsets that are multiples of
    # limit and inside the results, legacy and strict agree.
    for offset in (0, 3):
        assert legacy.search("bolt", limit=3, offset=offset) == svc.search("bolt", limit=3, offset=offset)


def test_get_product_unknown_raises(svc):
    with pytest.raises(ProductNotFound) as exc:
        svc.get_product("P-9999")
    assert isinstance(exc.value, KeyError)
    assert exc.value.args == ("P-9999",)
    assert str(exc.value) == "'P-9999'"  # KeyError.__str__ adds the quotes
    assert repr(exc.value) == "ProductNotFound('P-9999')"
    # Lookup is exact and case sensitive.
    with pytest.raises(ProductNotFound):
        svc.get_product("p-0001")


def test_constructor_and_method_signatures():
    assert str(inspect.signature(CatalogService.__init__)) == (
        "(self, products_path: 'str | Path | None' = None, *, page_mode: 'str' = 'strict')"
    )
    for name in ("search", "search_async"):
        sig = inspect.signature(getattr(CatalogService, name))
        assert list(sig.parameters) == ["self", "query", "category", "limit", "offset"]
        assert sig.parameters["limit"].default == 10
        assert sig.parameters["offset"].default == 0
        assert sig.parameters["category"].default is None
    assert CatalogService().page_mode == "strict"
