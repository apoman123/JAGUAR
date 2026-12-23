"""JAGUAR modeling package — Hugging Face transformers conventions.

Layout (transformers convention):
* ``configuration_jaguar.py`` — :class:`~transformers.PretrainedConfig`
  subclasses for every model component + the composite
  :class:`~jaguar.modeling.configuration_jaguar.JaguarConfig` +
  :func:`~jaguar.modeling.configuration_jaguar.jaguar_config_from_cfg`
  (YAML ``models.*`` namespaces → config).
* ``modeling_*.py`` — one module per component family, ``PreTrainedModel``
  implementations (energy is the documented torch-tolerant exception —
  INTERFACES §6.4).

Contracts: INTERFACES.md §6 (modeling) — class names, method signatures and
return shapes are unchanged from the §4 model contracts; only the
organization (package layout) and construction (config-first) migrate.

Import submodules directly until the package exports are finalized at
integration, e.g.
``from jaguar.modeling.modeling_predictor import ActionConditionedPredictor``.
"""
