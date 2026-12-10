PY := .venv/bin/python

.PHONY: help setup info ask eval ablate graph s1 s2 s3 s4 all clean

help:
	@echo "make setup   安装依赖"
	@echo "make info    查看语料与索引概况"
	@echo "make ask Q='GraphRAG 用什么算法做社区发现？' STAGE=graph"
	@echo "make eval    四阶段评测对比"
	@echo "make ablate  组件消融实验"
	@echo "make s1..s4  逐阶段教学脚本"
	@echo "make all     跑全部教学脚本"

setup:
	python3 -m venv .venv && $(PY) -m pip install -q --upgrade pip && $(PY) -m pip install -q numpy jieba

info:
	$(PY) cli.py info

Q ?= GraphRAG 用什么算法做社区发现？
STAGE ?= advanced
ask:
	$(PY) cli.py ask "$(Q)" --stage $(STAGE) --trace --show-context

eval:
	$(PY) cli.py eval

ablate:
	$(PY) cli.py ablate

graph:
	$(PY) cli.py graph

s1:
	$(PY) stages/s1_naive.py

s2:
	$(PY) stages/s2_advanced.py

s3:
	$(PY) stages/s3_graph.py

s4:
	$(PY) stages/s4_agentic.py

all: s1 s2 s3 s4

clean:
	rm -rf .index __pycache__ rag/__pycache__
