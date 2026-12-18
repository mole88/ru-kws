from ru_kws.models.bcresnet import BCResNets
from ru_kws.models.multiscale import MultiScaleBCResNet


def build_model(config, num_classes):
    model_cfg = config["model"]
    if model_cfg["name"] == "bcresnet_temporal":
        from .temporal_kd import TemporalBC
        return TemporalBC(model_cfg["mode"], num_classes)
    if model_cfg["name"] == "bcresnet_multiscale":
        if "pooling" in model_cfg or "use_se" in model_cfg:
            raise ValueError("bcresnet_multiscale has fixed attention pooling and no SE")
        return MultiScaleBCResNet(model_cfg["base_c"], num_classes)
    if model_cfg["name"] != "bcresnet":
        raise ValueError("Unsupported model")
    return BCResNets(
        base_c=model_cfg["base_c"],
        num_classes=num_classes,
        use_se=model_cfg.get("use_se", False),
        pooling=model_cfg.get("pooling", "avg"),
    )
