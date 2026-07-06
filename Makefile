.PHONY: install data index evaluate test lint api docker-build docker-run clean

install:
	pip install -r requirements.txt

data:
	python scripts/generate_kb_documents.py

index:
	python scripts/build_index.py

evaluate:
	python -m src.rag.evaluate

test:
	pytest --cov=src --cov-report=term-missing

lint:
	ruff check src/ tests/ scripts/

api:
	uvicorn src.rag.api:app --reload --port 8001

docker-build:
	docker build -t kb-search-rag:latest .

docker-run:
	docker compose up --build

clean:
	rm -rf models/*.joblib models/*.json
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache coverage.xml
