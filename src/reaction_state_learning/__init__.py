"""Independent, atom-aligned multi-state learning (not the legacy KG/adapter)."""

STATES = ("clean", "CO", "CHO", "NH2", "CO_NH2", "CHO_NH2", "CONH2", "HCONH2")
RELATIONS = (
    ("CO_coadsorption", {"clean": 1, "CO": -1, "NH2": -1, "CO_NH2": 1}),
    ("CHO_coadsorption", {"clean": 1, "CHO": -1, "NH2": -1, "CHO_NH2": 1}),
    ("CO_coupling", {"CO_NH2": -1, "CONH2": 1}),
    ("CHO_coupling", {"CHO_NH2": -1, "HCONH2": 1}),
)
CHANGE_PAIRS = (("CO", "CO_NH2"), ("NH2", "CO_NH2"),
                ("CHO", "CHO_NH2"), ("NH2", "CHO_NH2"),
                ("CO_NH2", "CONH2"), ("CHO_NH2", "HCONH2"))
RELATION_PAIRS = ((0, 1), (2, 3), (4,), (5,))

