"""The NIH CDE Repository: each data element, with its first designation as the canonical.

The source side holds the element's other designations whose tags are all
name or question tags, in ``NAME_TAGS``. ``items`` removes the word
"Deprecated" from those that start with it. A designation is a question text
when a tag names a question, for example ``Preferred Question Text``, or when
it ends with a question mark.

The description is the first definition, and ``common.star`` pairs the other
definitions with it. NCI's elements copy their definitions from caDSR, so
``items`` cleans them in the same way as caDSR's.

Each value is its meaning, or its permissible value when it has no meaning, in
the element's order. ``common.value_labels`` removes the codes written before
the values, as in ``0= None``, under the rules in its docstring. The type is
the element's own datatype, for example ``Value List``.
"""

from collections import defaultdict

from embedding_model.pairs.common import (
    CURRENT,
    RETIRED,
    Item,
    Text,
    cadsr_definition,
    undeprecated,
    value_labels,
    without_java,
)
from embedding_model.sources.common import report_new

# The NIH CDE Repository also lists some of caDSR's elements, with NCI as their
# steward. Their definitions are caDSR's, so items cleans them in the same way.
# cadsr_definition() removes caDSR's curation marks and turns its concept joins
# into spaces. without_java() removes the phrase about a Java type. Other
# stewards' definitions get the usual cleaning only.
CADSR_STEWARD = "NCI"
# The registration statuses that the repository's guides list, and Retired.
STATUSES = {
    "Incomplete": CURRENT,
    "Candidate": CURRENT,
    "Recorded": CURRENT,
    "Qualified": CURRENT,
    "Standard": CURRENT,
    "Preferred Standard": CURRENT,
    "Retired": RETIRED,
}
# The designation tags whose designations name the element or ask its
# question. A designation with no tag is a name too.
NAME_TAGS = {
    "Alternate Question Text",
    "Alternative Question Text",
    "Application Standard Question Text",
    "Common Formats - Patient Safety",
    "Display Name",
    "Full Name",
    "Health",
    "ISO",
    "In the past 7 days",
    "LOINC",
    "Long Common Name",
    "Long Name",
    "NBSTRN Krabbe disease",
    "NICHD",
    "Preferred Question Text",
    "Primary Name",
    "Question",
    "Question Text",
    "Question text",
    "RADx Question Text",
    "RADx-UP Variable Name",
    "Short Name",
    "Shortname",
    "Suggested Question Text",
}
# The tags whose designations are not names:
# - instructions to the person who fills a form ("Answer this question only
#   if ...")
# - LOINC's consumer names, which the LOINC reader leaves out too
# - notes about an instrument
OTHER_TAGS = {
    "Consumer Name ALPHA",
    "Guide For Use",
    "Guide For Use - HERF.Q16",
    "SAH",
    "Short Description",
}
TAG_SEPARATOR = "|"


def by_element(frame, column):
    """A table's texts by element, in the element's own order."""
    ordered = frame.sort_values(["tiny_id", "position"], kind="stable")
    return ordered.groupby("tiny_id")[column].agg(list).to_dict()


def items(tables):
    """The repository's data elements as items.

    Args:
        tables (dict[str, pd.DataFrame]): The tables ``sources fetch`` wrote.

    Returns:
        list[Item]: One item per element.
    """
    elements = tables["elements"]
    report_new(
        elements.registration_status,
        set(STATUSES),
        "registrationStatus",
        "read as current",
    )
    designations = tables["designations"].sort_values(
        ["tiny_id", "position"], kind="stable"
    )
    tags = designations.tags.str.split(TAG_SEPARATOR)
    every_tag = tags.explode()
    report_new(
        every_tag[every_tag != ""],
        NAME_TAGS | OTHER_TAGS,
        "a designation's tags",
        "its designations not used",
    )
    named = tags.map(
        lambda listed: all(tag in NAME_TAGS or tag == "" for tag in listed)
    )
    names = defaultdict(list)
    for row in designations[named].itertuples():
        designation = undeprecated(row.designation)
        if designation.strip():
            asks = designation.rstrip().endswith("?")
            question = "question" in row.tags.casefold() or asks
            names[row.tiny_id].append(
                Text(designation, row.tags or "designation", question)
            )
    definitions = tables["definitions"]
    copied = definitions.tiny_id.isin(
        elements.tiny_id[elements.steward == CADSR_STEWARD]
    )
    definitions = definitions.assign(
        definition=definitions.definition.where(
            ~copied,
            definitions.definition.map(
                lambda text: without_java(cadsr_definition(text))
            ),
        )
    )
    described = by_element(definitions, "definition")
    values = tables["values"]
    labels = values.value_meaning_name.where(
        values.value_meaning_name != "", values.permissible_value
    )
    listed = {
        element: value_labels(element_values)
        for element, element_values in by_element(
            values.assign(label=labels), "label"
        ).items()
    }
    source_items = []
    for row in elements.itertuples():
        own = names[row.tiny_id]
        definitions = described.get(row.tiny_id, [])
        source_items.append(
            Item(
                id=row.tiny_id,
                canonical=own[0].text if own else "",
                type=row.datatype,
                description=next(iter(definitions), ""),
                descriptions=definitions[1:],
                lists=[("", listed[row.tiny_id])] if row.tiny_id in listed else [],
                texts=own[1:],
                status=STATUSES.get(row.registration_status, CURRENT),
                open=row.open,
            )
        )
    return source_items
