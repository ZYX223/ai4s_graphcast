"""Pinned Google DeepMind WeatherNext/GenCast source package.

Upstream v0.2 uses an implicit namespace package and therefore has no
``__init__.py``.  This integration-only marker makes the vendored tree a
regular package so it wins deterministically over any unrelated ``graphcast``
installation when its parent directory is first on ``sys.path``.
"""
