"""NanoEvents schema: SIDM's LLPNanoAODSchema, plus SIDM's local2global patch.

``sidm.tools.llpnanoaodschema.LLPNanoAODSchema`` adds the DSAMuon collection,
the Muon <-> DSAMuon segment-match cross references, and (by importing
``sidm.tools.gen``) a cycle-safe GenPart ``distinctParent`` kernel. The
vertex tables (PatMuonVertex, PatDSAMuonVertex, DSAMuonVertex and their
RefittedTracks) are plain collections there; their leg indices point at Muon
or DSAMuon depending on the table, so candidates.py resolves them itself.

Three compatibility fixes for newer coffea, none changing SIDM's schema:

- LLPNanoAOD's DSAMuon table has no ``mass`` branch, and coffea >= 2025.x
  validates PtEtaPhiMCandidate records on construction ("missing temporal
  coordinate"). ``DiMuSchema`` adds ``DSAMuon_mass`` = muon mass through
  coffea's own ``full_like_items`` hook, the mechanism coffea uses for
  ``Photon_mass``. Older coffea without the hook ignores it.
- LLPNanoAOD's extended GenPart table adds ``px, py, pz`` next to NanoAOD's
  ``pt, eta, phi``, and the same validation rejects both representations in
  one record ("conflicting azimuthal coordinate representations").
  ``DiMuSchema`` renames them to ``GenPart_extPx/extPy/extPz`` through
  coffea's ``rename_items`` hook (used by coffea for ``Electron_energy``).
- LLPNanoAOD stores its index columns (``Muon_dsaMatchNidx``,
  ``DSAMuon_muonMatchNidx``) as floats, and coffea's ``local2global`` raises
  unless the global index comes out int64. SIDM replaces it in
  ``sidm/tools/sidm_processor.py`` (``_patched_local2global``); that module
  needs fastjet, so the same function is installed here instead. The
  processor imports this module, so the patch is also active on Dask workers.
"""

import awkward as ak
import coffea.nanoevents.transforms as _transforms
import numpy as np
from sidm.tools.llpnanoaodschema import LLPNanoAODSchema

__all__ = ["DiMuSchema", "LLPNanoAODSchema"]

MUON_MASS = 0.1056583755


class DiMuSchema(LLPNanoAODSchema):
    """SIDM's LLPNanoAODSchema plus DSAMuon_mass and renamed GenPart momenta (see module docstring)."""

    full_like_items = {
        **getattr(LLPNanoAODSchema, "full_like_items", {}),
        "DSAMuon_mass": (_transforms.full_like_from_offsets_form, ("oDSAMuon", MUON_MASS)),
    }
    rename_items = {
        **getattr(LLPNanoAODSchema, "rename_items", {}),
        "GenPart_extPx": "GenPart_px",
        "GenPart_extPy": "GenPart_py",
        "GenPart_extPz": "GenPart_pz",
    }


def _patched_local2global(stack):
    """Copy of sidm.tools.sidm_processor._patched_local2global.

    Original: index,target_offsets,!local2global
    Turn jagged local index into global index
    """
    target_offsets = ak.Array(stack.pop())
    index = ak.Array(stack.pop())
    index = index.mask[index >= 0] + target_offsets[:-1]
    index = index.mask[index < target_offsets[1:]]

    out = ak.flatten(ak.fill_none(index, -1), axis=None)
    out = ak.values_astype(out, np.int64)

    stack.append(out)


_transforms.local2global = _patched_local2global
