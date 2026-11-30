# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hussain Khan and contributors
# Makes `pytest examples/ --siliconize-target ...` work from a checkout even before siliconize is
# (re)installed; an installed siliconize registers the same plugin through its pytest11 entry point.
pytest_plugins = ["siliconize.pytest_plugin"]
