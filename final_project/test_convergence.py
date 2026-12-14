import pytest
from .convergence import check_epoch

def test_replay_guard():
    row={'train_nll':.6,'validation':{'nll':.7,'accuracy':.5}}
    check_epoch(row,row)
    with pytest.raises(ValueError):check_epoch({**row,'train_nll':.61},row)
