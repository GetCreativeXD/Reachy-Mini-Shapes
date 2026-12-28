"""From a brand to a product: "Acme" and "a remote control" become a Acme remote control.

A brand makes many things, so its name alone does not say what you are holding. Two clues tell
the type of thing: the words on the package ("95 count tissues"), and what CLIP sees. Brand and
type together are then looked up in UPCitemdb, a catalog of products in shops.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from shape_ai.reading.object_text import CLEAR
from shape_ai.reading.text_reader import Line

from .wikipedia import first_sentences, get_json, without_article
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

# "trial" is the free part, without an account: 20 searches a day.
CATALOG = "https://api.upcitemdb.com/prod/trial/search"
OFFLINE = "I could not reach the product catalog."
BUSY = "The product catalog allows only 20 searches a day, or is too busy."
TIMEOUT = 8  # seconds
SENTENCES = 2
LONGEST = 300  # characters
PROOF = 2  # so many more words must be both on the object and in the name of the product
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
    """The product in the catalog that fits best. LookupFailed if the catalog does not answer.

    Only the brand and the type are sent, such as "Acme remote control".
    """
    thing = without_article(kind)
    reply = get_json(CATALOG, {"s": f"{brand} {thing}", "type": "product"}, OFFLINE, BUSY, TIMEOUT)
    known = set(simple(f"{brand} {thing}").split()) | COMMON
    printed = {
        word for line in lines if line.certainty >= CLEAR for word in simple(line.text).split()
        if len(word) > 2 and word not in known
    }
    best, proof = None, -1
    for item in reply.get("items", []):
        title = simple(item.get("title", ""))
        if not is_that_brand(brand, item) or not is_that_type(thing, item):
            continue
        shared = len(printed & set(title.split()))
        if shared > proof:  # the first one wins a tie: the catalog puts the best first
            best, proof = item, shared
    if best is None:
        return None
    about = first_sentences(best.get("description") or "", SENTENCES, LONGEST)
    return Product(" ".join(best["title"].split()), about, proof >= PROOF)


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
