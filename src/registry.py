"""Register installed backends explicitly. Each stage reads and writes the run artifact contract."""
BACKENDS = {}


def register(stage, name, adapter):
    choices=BACKENDS.setdefault(stage,{})
    if name in choices:
        raise ValueError(f"Duplicate {stage} backend {name}")
    choices[name]=adapter


def resolve(stage, name):
    try:
        return BACKENDS[stage][name]
    except KeyError as exc:
        raise ValueError(f"Unknown {stage} backend {name}. Available: {list(BACKENDS.get(stage,{}))}") from exc