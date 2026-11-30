"""DiMuTagger: displaced di-muon tagger studies on LLPNanoAOD.

Modules:
    config      load config.yaml
    samples     samples/samples.yaml -> coffea fileset (via sidm location YAMLs)
    schema      SIDM's LLPNanoAODSchema
    candidates  dimuon-vertex candidates (PatMuonVertex, PatDSAMuonVertex,
                DSAMuonVertex) as flat arrays, with derived quantities
    truth       gen-ancestry walk, DSA Delta R matching, truth labels
    processor   DiMuProcessor: histograms, cutflow, parquet skims
    runner      executors (coffea-casa Dask via sidm), run / save helpers
    plotting    shape plots and tables from the processor output
    datasets    skims -> training / validation parquet
    examine     plots and tables from the training / validation parquet

This file imports nothing heavy.
"""

__version__ = "0.1.0"
