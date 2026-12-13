"""Run the README "Quick start" code blocks verbatim (CPU, small settings) and
check that the hyperparameters they set are the ones actually used."""
import pathlib
import re
import warnings

import pytest

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"


def _quickstart_blocks():
    text = README.read_text(encoding="utf-8")
    start = text.index("## Quick start")
    end = text.index("\n## ", start + 1)
    return re.findall(r"```python\n(.*?)```", text[start:end], flags=re.S)


def test_readme_quickstart_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)          # legacy fit() may write TensorBoard logs here
    blocks = _quickstart_blocks()
    assert len(blocks) == 3              # estimate, tune, legacy fit

    ns = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile(blocks[0], "README:quickstart", "exec"), ns)
    assert not [w for w in caught if "unknown hparams" in str(w.message)]

    res = ns["res"]
    # the settings in the example are the ones used
    for k, v in ns["hparams"].items():
        assert res.hparams[k] == v, k
    assert len(res.diagnostics["train_g"]["epoch"]) == ns["hparams"]["max_epochs"]
    assert list(res.estimates["intervention"]) == ["a0", "a1"]
    assert res.estimates["psi"].between(0, 1).all()
    assert (res.estimates["se"] > 0).all()
    ate = ns["ate"]
    assert abs(ate.est - (res.ral("a1").est - res.ral("a0").est)) < 1e-12

    exec(compile(blocks[1], "README:tune", "exec"), ns)
    best, res = ns["best"], ns["res"]
    assert set(best) == set(ns["candidates"])
    for k, v in best.items():
        assert v in ns["candidates"][k]
        assert res.hparams[k] == v, k
    assert len(res.diagnostics["train_g"]["epoch"]) == best["max_epochs"]

    exec(compile(blocks[2], "README:legacy", "exec"), ns)
    for name in ("psi_0", "psi_1"):
        assert 0 <= ns[name].est <= 1 and ns[name].se > 0
    assert "ATE" in capsys.readouterr().out


def test_legacy_hparam_names_warn():
    from dltmle.function.fit import _resolve_hparams
    with pytest.warns(UserWarning, match=r"dim_emb -> dim_model"):
        hp = _resolve_hparams({"dim_emb": 8, "hidden_size": 16}, "dltmle")
    assert hp["dim_model"] == 32          # ignored: default used
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _resolve_hparams({"dim_model": 8, "dim_feedforward": 16}, "dltmle")
        _resolve_hparams({"learning_rate": 1e-3}, "linear")   # SGD-era keys stay silent
