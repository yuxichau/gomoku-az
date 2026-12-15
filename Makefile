PY := .venv/bin/python

.PHONY: venv test smoke play list eval clean

venv:
	uv venv .venv --python 3.13
	uv pip install --python $(PY) -r requirements.txt

test:
	$(PY) tests/test_all.py

smoke:
	$(PY) -m gomoku.train --config configs/smoke.yaml

quick:
	$(PY) -m gomoku.train --config configs/quick.yaml

fast:
	$(PY) -m gomoku.train --config configs/fast.yaml

train:
	$(PY) -m gomoku.train --config configs/default.yaml

resume:
	$(PY) -m gomoku.train --config configs/default.yaml --resume

play:
	$(PY) -m gomoku.play --latest

dash:
	$(PY) -m gomoku.dashboard

list:
	$(PY) -m gomoku.play --list

eval:
	$(PY) -m gomoku.evaluate --a runs/main/ckpt/gen_0000 --b greedy --games 100

clean:
	rm -rf runs/smoke runs/main
