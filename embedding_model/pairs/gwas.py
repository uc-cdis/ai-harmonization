"""The GWAS Catalog: each ontology term, around its label, with the traits mapped to it.

A reported trait names its term in the study's own words, for example "Plasma
LDL cholesterol levels" for "low density lipoprotein cholesterol
measurement". A trait mapped to several terms is a text of each, as an
ambiguous name is in every other source. A trait that is its term's label
adds no other text, so ``items`` drops it.
"""

from embedding_model.pairs.common import Item, Text, clean, text_key


def items(tables):
    """The GWAS Catalog's terms as items, one per term with a trait mapped to it.

    A row without a term id or a label gives no item. A term whose only trait
    is its own label gives no item either.

    Args:
        tables (dict[str, pd.DataFrame]): The tables ``sources fetch`` wrote.

    Returns:
        list[Item]: One item per term, with its traits as texts.
    """
    mappings = tables["mappings"]
    mappings = mappings.assign(
        trait=mappings.trait.map(clean), term_label=mappings.term_label.map(clean)
    )
    mappings = mappings[
        (mappings.trait != "") & (mappings.term_label != "") & (mappings.term_id != "")
    ]
    mappings = mappings.drop_duplicates(["trait", "term_id"])
    mappings = mappings[
        mappings.trait.map(text_key) != mappings.term_label.map(text_key)
    ]
    return [
        Item(
            id=term_id,
            canonical=term_mappings.term_label.iloc[0],
            texts=[Text(trait, "reported trait") for trait in term_mappings.trait],
            open=bool(term_mappings.open.all()),
        )
        for term_id, term_mappings in mappings.groupby("term_id", sort=True)
    ]
