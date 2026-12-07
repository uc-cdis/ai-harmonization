"""What the source readers share.

``report_new`` prints the values of a field that a reader does not know yet.
``open_where`` says which items a restriction field allows to be used.
``open_count`` says how many items a fetch read, and how many are open.
``not_found`` says whether a download failed because the server has no such
page.
``stop_error`` is the error that stops a fetch whose pages are kept.
"""


def report_new(values, known, field, outcome):
    """Print each value of a field that is not among the known values, with its count.

    Args:
        values (pd.Series): The field, one value per item.
        known (set[str]): The values already decided on.
        field (str): The field's name, for the report.
        outcome (str): What a new value means for its items, for example
            ``not used``.
    """
    for value, count in values[~values.isin(known)].value_counts().items():
        print(f"  new value of {field}: {value!r} on {count:,} items, {outcome}")


def open_where(values, allowed, closed, field):
    """Whether each item's restriction field holds a value known to allow use.

    An item is used only when its field holds one of the ``allowed`` values.
    Any other value means it is not used. A value in neither ``allowed`` nor
    ``closed`` is new, so open_where prints it with its count, for someone to
    decide on.

    Args:
        values (pd.Series): The field, one value per item.
        allowed (set[str]): The values known to be open.
        closed (set[str]): The values known to be closed.
        field (str): The field's name, for the report.

    Returns:
        pd.Series: True where the item may be used.
    """
    report_new(values, allowed | closed, field, "not used")
    return values.isin(allowed)


def open_count(is_open, noun):
    """How many items there are, and how many of them are open and not open.

    Args:
        is_open (pd.Series): Whether each item is open.
        noun (str): What the items are, for example ``elements``.

    Returns:
        str: The count, for example ``3 elements: 1 open, 2 not open``.
    """
    opened = int(is_open.sum())
    return (
        f"{len(is_open):,} {noun}: {opened:,} open,"
        f" {len(is_open) - opened:,} not open"
    )


def not_found(error):
    """Whether a download failed because the server has no such page (404)."""
    response = getattr(error, "response", None)
    return response is not None and response.status_code == 404


def stop_error(page_shown, error):
    """The error that stops a fetch when a page cannot be downloaded, for a source that keeps its pages.

    Args:
        page_shown (str): What could not be downloaded, for the message, for
            example ``the codebook page <url>``.
        error (Exception): Why.

    Returns:
        RuntimeError: The error to raise.
    """
    return RuntimeError(
        f"{page_shown} could not be downloaded ({error})."
        " Fetch again. The next fetch does not ask for the kept pages again."
    )
