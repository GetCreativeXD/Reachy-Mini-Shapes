"""Find a company that is too small for Wikipedia, such as a local brewery or a cafe.

Two free lists, without an account and without a daily limit:

- Open Brewery DB: thousands of breweries, most of them in the United States.
- OpenStreetMap: the free map of the world, with shops, cafes and restaurants.

Many names occur twice in the world. So the whole own name must be printed on the object, and also
a word that says it is a company: "Acme" alone proves nothing, "Acme" and "Brewing" do. Only on a
coaster, which mostly comes from a brewery, "Acme" alone is enough to look for Acme Brewing.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from shape_ai.reading.text_reader import Line

from .spelling import corrected, look_alikes
from .wikipedia import LookupFailed, get_json
from .words import simple

BREWERIES = "https://api.openbrewerydb.org/v1/breweries/search"
MAP = "https://nominatim.openstreetmap.org/search"
RESULTS = 20
TIMEOUT = 8  # seconds
OFFLINE = "I could not reach the lists of companies."
BUSY = "The lists of companies did not want to answer right now."

BEER = set(
    "brewing brewery breweries brewers brewpub brew beer beers ale ales alehouse lager ipa stout "
    "pilsner taproom cider".split()
)
# Words that say "this is a company", but not which one.
COMPANY = BEER | set(
    "company co inc llc ltd corporation cafe coffee roasters restaurant bar grill pub pizza "
    "pizzeria bakery kitchen deli diner winery vineyards distillery distilling hotel shop store "
    "market bookstore books museum".split()
)
SMALL_WORDS = {"the", "and", "of", "a", "at"}
SHORTEST = 4  # letters in the own name, or it could be anything
LONGEST_NAME = 5  # words. A longer line is a sentence
MOST_SPELLINGS = 6  # how many other spellings we try. Every one is a question to the website
SHORTEST_LONG_WORD = "brewing"
LONG_WORDS = " ".join(sorted(w for w in COMPANY if len(w) >= len(SHORTEST_LONG_WORD)))

# What Open Brewery DB calls the size of a brewery.
SIZES = {
    "micro": "a small brewery", "nano": "a very small brewery", "brewpub": "a brewery with a pub",
    "regional": "a regional brewery", "large": "a large brewery", "closed": "a closed brewery",
    "taproom": "a brewery taproom", "contract": "a beer brand",
}
PLACES = {"shop", "amenity", "craft", "office", "tourism", "leisure"}  # what OpenStreetMap calls it


@dataclass(frozen=True)
class Company:
    name: str
    about: str  # "It is a small brewery in Springfield, Oregon."
    source: str
    link: str  # often the website of the company


def company_is_printed(name: str, text: str) -> bool:
    """Is the own part of the name on the object, and a word that says it is a company?

    A part of the second kind may be missing: "Acme ing Company" is still Acme Brewing Company.
    """
    words, printed = simple(name).split(), set(simple(text).split())
    own = {word for word in words if word not in COMPANY | SMALL_WORDS}
    return (
        sum(map(len, own)) >= SHORTEST and own <= printed
        and bool(printed & COMPANY)
    )


def is_whole_name(name: str, text: str) -> bool:
    """Is the own part of the name exactly what is on the object, with nothing else?

    "Acme Brewing" fits a coaster with "Acme", but "Acme Hill Brewing" does not, and neither does
    "Acme Brewing" if the coaster says "Acme Summer Party".
    """
    own, printed = (
        {word for word in simple(each).split() if word not in COMPANY | SMALL_WORDS}
        for each in (name, text)
    )
    return sum(map(len, own)) >= SHORTEST and own == printed


def find_company(lines: Sequence[Line], for_drinks: bool = False) -> Company | None:
    """The company whose name is on the object. None if we can't tell, or without an answer.

    lines: only the few largest ones, because their words are sent.
    for_drinks: could it be a coaster or a beer glass?
    """
    # "Acme Brcwing" becomes "Acme Brewing". Short words are left alone: "story" is not "store".
    lines = corrected(lines, LONG_WORDS, len(SHORTEST_LONG_WORD))
    text = " ".join(line.text for line in lines)
    words = simple(text).split()
    if not set(words) & COMPANY:
        if not for_drinks:
            return None  # nothing says that this is a company, so don't even ask
        try:
            fitting = [each for each in search_breweries(text) if is_whole_name(each.name, text)]
        except LookupFailed:
            return None
        return fitting[0] if len(fitting) == 1 else None  # with two, we can't tell which one
    # Everything together, and then only the lines that say "I am a company".
    texts = list(dict.fromkeys([text, " ".join(line.text for line in company_lines(lines))]))
    is_beer = for_drinks or bool(set(words) & (BEER | {"company", "co"}))
    searches: list[Callable[[str], list[Company]]] = [search_map]
    if is_beer:
        searches.insert(0, search_breweries)
    for search in searches:
        for each_text in texts:
            company = best_company(search, each_text)
            if company:
                return company
    if is_beer:  # was a letter of the name read wrong?
        for other_text in look_alikes(texts[-1], COMPANY)[:MOST_SPELLINGS]:
            company = best_company(search_breweries, other_text)
            if company:
                return company
    return None


def best_company(search: Callable[[str], list[Company]], text: str) -> Company | None:
    try:
        fitting = [each for each in search(text) if company_is_printed(each.name, text)]
    except LookupFailed:
        return None  # the other list may still know it
    # The name that explains most of the words says the most.
    words = set(simple(text).split())
    return max(
        fitting, key=lambda each: len(set(simple(each.name).split()) & words), default=None
    )


def company_lines(lines: Sequence[Line]) -> list[Line]:
    """The lines with a name and a word for a company: "Acme Coffee", but not "Coffee"."""
    chosen = []
    for line in lines:
        words = set(simple(line.text).split())
        if words & COMPANY and words - COMPANY - SMALL_WORDS and len(words) <= LONGEST_NAME:
            chosen.append(line)
    return chosen


def search_breweries(text: str) -> list[Company]:
    words = simple(text).split()
    own = " ".join(
        word for word in words if len(word) > 2 and word not in SMALL_WORDS
        and not any(known.endswith(word) for known in COMPANY)  # also "ing", a part of "brewing"
    )
    found = ask(BREWERIES, {"query": own, "per_page": RESULTS}) if own else []
    return [
        Company(
            each["name"],
            f"It is {SIZES.get(each.get('brewery_type'), 'a brewery')}"
            f"{at(each.get('address_1'))}{place(each.get('city'), each.get('state_province'))}.",
            "Open Brewery DB", each.get("website_url") or "",
        )
        for each in found if each.get("name")
    ]


def search_map(text: str) -> list[Company]:
    """This search needs the words as they are printed: "Jane's" and "Janes" are not the same."""
    found = ask(MAP, {
        "q": text, "format": "jsonv2", "addressdetails": 1, "extratags": 1, "limit": RESULTS,
        "accept-language": "en",
    })
    companies = []
    for each in found:
        if not each.get("name") or each.get("category") not in PLACES:
            continue
        where = each.get("address", {})
        city = where.get("city") or where.get("town") or where.get("village")
        kind = each.get("type", "place").replace("_", " ")
        kind = "shop" if kind == "yes" else kind
        companies.append(Company(
            each["name"],
            f"There is {'an' if kind[0] in 'aeiou' else 'a'} {kind} with this name"
            f"{place(city, where.get('state') or where.get('country'))}.",
            "OpenStreetMap",
            (each.get("extratags") or {}).get("website")
            or f"https://www.openstreetmap.org/{each.get('osm_type')}/{each.get('osm_id')}",
        ))
    return companies


def at(street: str | None) -> str:
    return f" at {street}" if street else ""


def place(city: str | None, state: str | None) -> str:
    where = ", ".join(filter(None, [city, state]))
    return f" in {where}" if where else ""


def ask(address: str, question: dict) -> list[dict]:
    """Both lists answer with a list of dictionaries."""
    return get_json(address, question, OFFLINE, BUSY, TIMEOUT, expected=list)
