import numpy as np
from atomistic_foundation.model.electronic_features import ElectronicFeatures, assemble, FEATURE_DIM

def test_feature_dim():
    assert FEATURE_DIM == 3

def test_assemble_shape():
    feats = [ElectronicFeatures(0.1, 0.75, 0.02), ElectronicFeatures(0.3, 0.76, 0.05)]
    arr = assemble(feats)
    assert arr.shape == (2, 3) and np.all(np.isfinite(arr))

def test_assemble_preserves_values():
    arr = assemble([ElectronicFeatures(fod=0.4, s_squared=0.75, no_occ_dev=0.1)])
    assert list(arr[0]) == [0.4, 0.75, 0.1]
