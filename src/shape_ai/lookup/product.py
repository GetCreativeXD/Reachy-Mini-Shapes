"""From a brand to a product: "Acme" and "a remote control" become a Acme remote control.

A brand makes many things, so its name alone does not say what you are holding. Two clues tell
the type of thing: the words on the package ("95 count tissues"), and what CLIP sees. Brand and
type together are then looked up in catalogs of products:

- Open Food Facts and Open Products Facts, made by volunteers. No account, no daily limit.
- UPCitemdb, only if those know nothing. It allows 20 searches a day, and we can do without it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from shape_ai.reading.object_text import CLEAR
from shape_ai.reading.text_reader import Line

from .wikipedia import LookupFailed, first_sentences, get_json, without_article
from .words import simple

TYPES_FILE = Path(__file__).with_name("product_types.txt")
SURE_TYPE = 0.55  # the same limit as "It looks like ..." in describe/wording.py

RATHER_SURE = 0.3
# Things that hold a product. For these, the words on them say more than the look.
PACKAGES = {
    "a bottle", "a jar", "a tin can", "a cardboard box", "a gift box", "a tissue box",
    "a plastic bag", "a soap dispenser", "a bottle of perfume", "a roll of toilet paper",
    "a chocolate bar", "candy", "a glass of beer", "a paper towel", "a bar of soap", "a jug",
}
# Things that carry a brand as an advertisement, and are not sold in shops under that name.
NOT_IN_SHOPS = {"a coaster", "a sticker", "a video game disc", "a sign with writing", "a flyer"}

OPEN_CATALOGS = (
    "https://world.openfoodfacts.org/cgi/search.pl",
    "https://world.openproductsfacts.org/cgi/search.pl",
)
RESULTS = 20
# "trial" is the free part, without an account: 20 searches a day.
CATALOG = "https://api.upcitemdb.com/prod/trial/search"
OFFLINE = "I could not reach the product catalog."
BUSY = "The product catalog did not want to answer right now."
TIMEOUT = 8  # seconds
SENTENCES = 2
LONGEST = 300  # characters
PROOF = 2  # so many more words must be both on the object and in the name of the product
AGE = re.compile(r"\b(\d+) (?:year|yr|yo\b)")
COMMON = set("the and for with new free size pack count made from your all inc".split())


@dataclass(frozen=True)
class Product:
    name: str
    about: str  # the description in the catalog, or ""
    is_certain: bool  # False: it fits the brand and the type, but others could fit as well


def read_types(file: Path = TYPES_FILE) -> dict[str, str]:
    """{"tissues": "tissues", "clean cloth": "a cleaning cloth", ...}, long words first."""
    types = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            words, name = line.split(" = ")
            types |= {word.strip(): name.strip() for word in words.split(",")}
    # "dish soap" must be tried before "soap".
    return dict(sorted(types.items(), key=lambda pair: len(pair[0]), reverse=True))


def printed_type(lines: Sequence[Line]) -> str | None:
    """The type of product that the package names itself, or None."""
    text = " | ".join(simple(line.text) for line in lines if line.certainty >= CLEAR)
    for words, name in read_types().items():
        if f" {words} " in f" {text} ":
            return name
    return None


def find_type(lines: Sequence[Line], kinds: dict[str, float]) -> str | None:
    """What type of thing is it? None if we can't tell.

    A coaster with "IPA" on it is not a beer. So the printed words only count for a package,
    or if CLIP has no good idea of what it sees.
    """
    if not kinds:
        return printed_type(lines)
    name = max(kinds, key=kinds.get)
    if name in PACKAGES or kinds[name] < RATHER_SURE:
        printed = printed_type(lines)
        if printed:
            return printed
    return name if kinds[name] >= SURE_TYPE else None


def find_product(brand: str, kind: str, lines: Sequence[Line]) -> Product | None:
    """The product that fits best. None if no catalog knows one, or if they don't answer.

    Only the brand and the type are sent, such as "Acme remote control".
    """
    thing = without_article(kind)
    for search in (search_open_catalogs, search_shops):
        try:
            product = choose_product(search(f"{brand} {thing}"), brand, thing, lines)
        except LookupFailed:
            continue  # brand and type are still worth saying
        if product:
            return product
    return None


def search_open_catalogs(words: str) -> list[dict]:
    """Ask both open catalogs, and give the products the same fields as those of UPCitemdb."""
    items, answers = [], 0
    for catalog in OPEN_CATALOGS:
        try:
            reply = get_json(catalog, {
                "search_terms": words, "action": "process", "json": 1, "page_size": RESULTS,
                "fields": "product_name,brands,categories,generic_name,quantity",
            }, OFFLINE, BUSY, TIMEOUT)
        except LookupFailed:
            continue
        answers += 1
        items += [
            {
                "title": each.get("product_name") or "", "brand": each.get("brands") or "",
                "category": each.get("categories") or "",
                "description": each.get("generic_name") or "",
            }
            for each in reply.get("products", []) if each.get("product_name")
        ]
    if not answers:
        raise LookupFailed(OFFLINE)
    return items


def search_shops(words: str) -> list[dict]:
    question = {"s": words, "type": "product"}
    return get_json(CATALOG, question, OFFLINE, BUSY, TIMEOUT).get("items", [])


def choose_product(
    items: Sequence[dict], brand: str, thing: str, lines: Sequence[Line]
) -> Product | None:
    known = set(simple(f"{brand} {thing}").split()) | COMMON
    printed = {
        word for line in lines if line.certainty >= CLEAR for word in simple(line.text).split()
        if len(word) > 2 and word not in known
    }
    printed_numbers = set(re.findall(r"\d+", " ".join(line.text for line in lines)))
    best, best_score = None, (-1, False)
    for item in items:
        title = simple(item.get("title", ""))
        if not is_that_brand(brand, item) or not is_that_type(thing, item):
            continue
        if set(AGE.findall(title)) - printed_numbers:  # aged 12 years is not aged 10 years
            continue
        # Some names in the open catalogs are not in English. We like those with the type better.
        named = is_that_type(thing, {"title": item["title"]})
        score = (len(printed & set(title.split())), named)
        if score > best_score:  # the first one wins a tie: the catalog puts the best first
            best, best_score = item, score
    if best is None:
        return None
    about = first_sentences(best.get("description") or "", SENTENCES, LONGEST)
    return Product(" ".join(best["title"].split()), about, best_score[0] >= PROOF)


def is_that_brand(brand: str, item: dict) -> bool:
    return f" {simple(brand)} " in f" {simple(item.get('title', ''))} {simple(item.get('brand', ''))} "


def is_that_type(thing: str, item: dict) -> bool:
    """Is the first word of the type in the title or the category? "remote control" -> "remote"."""
    first = simple(thing).split()[0].rstrip("s")
    places = f"{item.get('title', '')} {item.get('category', '')}"
    return any(word.rstrip("s") == first for word in simple(places).split())


def product_sentences(product: Product) -> str:
    """What to say about it. A guess must sound like a guess."""
    if product.is_certain:
        start = f"A product catalog calls it: {product.name}."
    else:
        start = f"I can't see which model it is. One that fits is: {product.name}."
    return f"{start} {product.about}".strip()
