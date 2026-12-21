# SPDX-License-Identifier: Apache-2.0
"""Fly2Twin scene package (.f2t): the hand-over format to simulators and other platforms.

reader.py reads and checks packages with the standard library only (another project may copy that one file);
writer.py builds a package from a recon export. Format and interfaces: recon/docs/SCENE_PACKAGE.md.
"""

from .reader import FORMAT, VERSION, PackageError, ScenePackage, open_package

__all__ = ['FORMAT', 'VERSION', 'PackageError', 'ScenePackage', 'open_package']
