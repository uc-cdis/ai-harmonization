"""dbGaP: each variable of each study, with its description as the canonical.

A variable of one study is one item. The type is the one that ``sources
fetch`` read: mostly dbGaP's calculated type. The values are the labels of
its coded values, in the dictionary's order. The source side holds the
variable's name and its study's accession, which leakage prevention reads.
"""

from embedding_model.pairs.common import Item, Text

KEY = ["study", "table", "variable"]


def items(tables):
    """dbGaP's variables as items, one per variable of each study.

    Args:
        tables (dict[str, pd.DataFrame]): The tables ``sources fetch`` wrote.

    Returns:
        list[Item]: One item per variable of each study.
    """
    values = tables["values"].sort_values([*KEY, "position"], kind="stable")
    labels = values.groupby(KEY).label.agg(list)
    variables = tables["variables"].join(labels.rename("labels"), on=KEY)
    return [
        Item(
            id=f"{row.study}:{row.variable}",
            canonical=row.description,
            type=row.type,
            lists=[("", row.labels)] if isinstance(row.labels, list) else [],
            texts=[Text(row.name, "variable name", study=row.study)],
            open=bool(row.open),
        )
        for row in variables.itertuples()
    ]
