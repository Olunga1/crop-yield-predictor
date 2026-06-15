.PHONY: install data train api dashboard test lint format docker-up docker-down

install:
	pip install -r requirements-dev.txt

data:
	python -m src.data_gen

train:
	python -m src.model

api:
	uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run app/dashboard.py

test:
	pytest

lint:
	ruff check .

format:
	ruff format .

docker-up:
	docker compose up --build

docker-down:
	docker compose down
