# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The Muon optimisers: groups without gradients, state of another layout."""

import pytest
import torch

from mirap.optim import BatchedMuon, HybridMuon


def test_a_group_without_gradients_is_left_alone():
    torch.manual_seed(0)
    used, idle = torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.randn(5, 2))
    opt = BatchedMuon([{"params": [used]}, {"params": [idle]}], lr=0.1)
    before_used, before_idle = used.detach().clone(), idle.detach().clone()
    used.grad = torch.randn(4, 3)
    opt.step()
    assert not torch.equal(used, before_used)
    torch.testing.assert_close(idle, before_idle, rtol=0, atol=0)
    assert idle not in opt.state


def test_state_of_another_number_of_optimisers_is_refused():
    torch.manual_seed(0)
    named = [("w", torch.nn.Parameter(torch.randn(4, 3))), ("b", torch.nn.Parameter(torch.randn(3)))]
    both = HybridMuon(named, lr=1e-2, weight_decay=0.0)
    only_adam = HybridMuon(named[1:], lr=1e-2, weight_decay=0.0)
    assert len(both.opts) == 2 and len(only_adam.opts) == 1
    with pytest.raises(ValueError, match="state of 1 optimisers, this one has 2"):
        both.load_state_dict(only_adam.state_dict())
    both.load_state_dict(both.state_dict())
