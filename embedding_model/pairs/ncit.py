"""NCIt: each concept, with its preferred name as the canonical.

The source side holds the concept's synonyms of the same meaning:

- NCIt's own synonyms (SY) and other sources' preferred terms (PT)
- antiquated terms (AQ, AQS) and display names (DN)
- abbreviations (AB) and brand names (BR, FB)
- country codes, for example ``USA`` (CA2, CA3, CS)

Number codes (CNU) are not names, so they give no pairs.

The description is the concept's first definition. A ``DEFINITION`` comes
before an ``ALT_DEFINITION``, and NCI's definition before another source's.
``common.star`` pairs the other definitions with it. NCIt can end a definition
with its source, for example "(NCI)", and ``without_source`` removes this
source.

A concept with value lists gives its pairs once for each distinct list. NCIt
gives the values no order, so ``items`` sorts them by name.

EVS's history can name a replacement for a retired or obsolete concept. The
concept then gives its names to the replacement.
"""

import re
from collections import defaultdict

from embedding_model.pairs.common import CURRENT, DRAFT, RETIRED, Item, Text, clean
from embedding_model.sources.common import report_new
from embedding_model.sources.ncit import RETIRED_STATUSES

# Synonyms (SY), preferred terms (PT), antiquated terms (AQ, AQS), display
# names (DN), abbreviations (AB), brand names (BR, FB) and country codes (CA2,
# CA3, CNU, CS).
SAME_MEANING = {
    "SY",
    "PT",
    "AQ",
    "AQS",
    "DN",
    "AB",
    "BR",
    "FB",
    "CA2",
    "CA3",
    "CNU",
    "CS",
}
# Grammar forms (AD), headers (HD), chemical structures (SN) and drug study
# codes (CN).
NOT_SAME_MEANING = {"AD", "HD", "SN", "CN"}
DRAFT_STATUSES = {"Provisional_Concept", "Concept_Pending_Approval"}
CURRENT_STATUSES = {"", "Header_Concept"}
# A source at the end of a definition, as in "(NCI)" or "(NCI04)".
MARKER = re.compile(r"\s*\(([^()]+)\)\s*$")


def status_of(statuses):
    """A concept's status, from NCIt's ``Concept_Status`` values joined by ``|``."""
    listed = set(statuses.split("|"))
    if listed & RETIRED_STATUSES:
        return RETIRED
    if listed & DRAFT_STATUSES:
        return DRAFT
    return CURRENT


def without_source(definition, sources):
    """A definition without a trailing source of NCIt's, for example ``(NCI)``.

    without_source also removes a source with a two-digit year, for example
    ``(NCI04)``. It keeps a source inside a parenthesis left open, as in
    ``(for the Abcd (NCI)``.

    Args:
        definition (str): The definition.
        sources (set[str]): The definition sources that NCIt lists, in upper
            case.

    Returns:
        str: The definition without its source.
    """
    match = MARKER.search(definition)
    if match:
        marker = match.group(1).upper()
        dated = marker[-2:].isdigit() and marker[:-2] in sources
        before = definition[: match.start()]
        left_open = before.count("(") > before.count(")")
        if not left_open and (marker in sources or dated):
            return before
    return definition


def items(tables):
    """NCIt's concepts as items.

    Args:
        tables (dict[str, pd.DataFrame]): The tables ``sources fetch`` wrote.

    Returns:
        list[Item]: One item per concept.
    """
    concepts = tables["concepts"]
    synonyms = tables["synonyms"]
    report_new(
        synonyms.term_type, SAME_MEANING | NOT_SAME_MEANING, "term_type", "not used"
    )
    report_new(
        concepts.status.str.split("|").explode(),
        RETIRED_STATUSES | DRAFT_STATUSES | CURRENT_STATUSES,
        "Concept_Status",
        "read as current",
    )
    texts = defaultdict(list)
    for row in synonyms[synonyms.term_type.isin(SAME_MEANING)].itertuples():
        texts[row.code].append(Text(row.name, row.term_type))
    definitions = tables["definitions"]
    ranked = definitions.assign(
        rank=(definitions.kind != "DEFINITION") * 2 + (definitions.source != "NCI")
    ).sort_values(["code", "rank"], kind="stable")
    sources = set(definitions.source.str.upper()) - {""}
    described = defaultdict(list)
    for row in ranked.itertuples():
        described[row.code].append(without_source(row.definition, sources))
    lists = defaultdict(dict)
    for (code, association), group in tables["values"].groupby(["code", "association"]):
        cleaned_values = set(map(clean, group.value)) - {""}
        values = tuple(
            sorted(cleaned_values, key=lambda value: (value.casefold(), value))
        )
        if values:
            lists[code].setdefault(values, association)
    replacement_rows = tables["replacements"]
    replaced_by = defaultdict(list)
    for row in replacement_rows[replacement_rows.replacement_code != ""].itertuples():
        replaced_by[row.code].append(row.replacement_code)
    return [
        Item(
            id=row.code,
            canonical=row.preferred_name,
            description=next(iter(described[row.code]), ""),
            descriptions=described[row.code][1:],
            lists=[(name, list(values)) for values, name in lists[row.code].items()],
            texts=texts[row.code],
            status=status_of(row.status),
            replaced_by=replaced_by[row.code],
            open=row.open,
        )
        for row in concepts.itertuples()
    ]
