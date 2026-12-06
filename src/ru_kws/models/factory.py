from ru_kws.models.bcresnet import BCResNets


def build_model(config, num_classes):
    model_cfg = config["model"]
    if model_cfg["name"] != "bcresnet":
        raise ValueError("Unsupported model")
    return BCResNets(
        base_c=model_cfg["base_c"],
        num_classes=num_classes,
        use_se=model_cfg.get("use_se", False),
        pooling=model_cfg.get("pooling", "avg"),
    )
