.PHONY: help setup dev api web admin build test check

help:
	@printf '%s\n' \
		'make setup   安装 Python 与双前端依赖' \
		'make dev     一键启动 1 个服务端 (8202) + 2 个前端 (Web 5202 + Admin 5203)' \
		'make api     单独启动 FastAPI + Harness 后端 (127.0.0.1:8202)' \
		'make web     单独启动陪伴对话前端 (127.0.0.1:5202)' \
		'make admin   单独启动后台设置与 Harness 观测工作台 (127.0.0.1:5203)' \
		'make build   构建 Web 与 Admin 双前端生产产物' \
		'make check   执行 TypeScript 类型检查、双前端构建与后端自动化单测'

setup:
	uv sync --extra dev
	pnpm install

dev:
	python3 scripts/dev.py

api:
	.venv/bin/uvicorn companion_app.main:app --reload --host 127.0.0.1 --port 8202

web:
	pnpm run dev:web

admin:
	pnpm run dev:admin

build:
	pnpm run build

test:
	.venv/bin/pytest -q

check:
	pnpm run typecheck
	pnpm run build
	.venv/bin/pytest -q
