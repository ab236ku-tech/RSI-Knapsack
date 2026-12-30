"""Public names and experiment factors. Legacy IDs are only for reading older files."""

FIXED = "RSI-Transformer-FixedTemp"
ADAPTIVE = "RSI-Transformer-AdaptiveTemp"
CAPACITY = "RSI-Transformer-AdaptiveTemp-CapacityAware"
MODELS = (FIXED, ADAPTIVE, CAPACITY)
LEGACY = {"A": FIXED, "A20": FIXED, "B": ADAPTIVE, "B20": ADAPTIVE, "B2": CAPACITY}


def canonical(value):
    return LEGACY.get(value, value)


def method_id(model, schedule="none", k=1):
    if model not in MODELS:
        raise ValueError(model)
    if k == 1 and schedule == "none":
        return model + "__Deterministic"
    if k < 2 or schedule not in ("fixed", "staged"):
        raise ValueError((schedule, k))
    return f"{model}__ParetoArchive__K{k}__{schedule.title()}Temp"


def factors(method):
    model, decoder, *parts = method.split("__")
    if decoder == "Deterministic":
        schedule, k = "none", 1
    else:
        k = int(parts[0][1:])
        schedule = parts[1].removesuffix("Temp").lower()
    if method_id(model, schedule, k) != method:
        raise ValueError(method)
    return dict(
        model=model,
        training_temperature="fixed" if model == FIXED else "adaptive",
        capacity_aware=int(model == CAPACITY),
        decoder=decoder,
        k_per_preference=k,
        inference_temperature=schedule,
    )


def display(method):
    f = factors(method)
    return f"{f['model']} | {f['decoder']} | K={f['k_per_preference']} | inference_temp={f['inference_temperature']}"


def run_name(model, seed):
    return f"{model}_seed{seed}"
