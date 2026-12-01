# Product Catalog — starter kit

This repo gives you the data layer for the pre-task. You build the agent on top
of it.

**The task itself is on the brief you were sent.** This README covers only what
is in the box.

```
data/products.json     63 products, 10 categories
catalog/service.py     the catalog backend your agent calls
eval/queries.json      20 query -> expected product pairs, for section 5
```

## The catalog service

```python
from catalog import CatalogService, ProductNotFound

svc = CatalogService()

svc.search("hex bolt")                        # ranked rows
svc.search("cable", category="Cables & Wiring", limit=5, offset=0)
await svc.search_async("cable")               # same, for async callers
svc.get_product("P-0001")                     # one row, raises ProductNotFound
svc.list_categories()                         # every category in the data
svc.all_products()                            # the whole catalog
```

`search()` ranks on name, code and description with simple keyword overlap.
That is all it does. The hybrid scoring, confidence thresholds and
disambiguation the task asks for are yours to build on top — do not expect this
layer to do them for you.

## Product schema

| field | notes |
|---|---|
| `id` | string, stable, the primary key |
| `code` | the SKU as entered by the merchandising team |
| `name` | the display name |
| `category` | free text |
| `description` | free text, length varies a lot |
| `price` | number, or `null` |
| `currency` | ISO code |
| `uom` | unit of measure — `PCS`, `MTR`, `BOX`, `SET`, `ROL`, `PRS` |
| `stock` | number, or `null` |

## Before you build on it

This is a real catalog export and it is supplied as-is. **Treat
`CatalogService` the way you would treat a third-party API you did not write
and cannot patch:** verify that it does what its signature says before you build
a feature on top of it, and say in your write-up what you verified and how.

Do not edit `data/products.json` or `catalog/service.py`. If something in either
one looks wrong to you, that is a finding — put it in the write-up.

## Requirements

Python 3.10+. The data layer itself has no third-party dependencies; add
whatever your agent needs to your own `requirements.txt`.
