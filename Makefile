.PHONY: help install dev run test clean docker-build docker-run format lint

help:
	@echo "AutoML Engine - Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make dev           - Install dev dependencies"
	@echo "  make run           - Run the application"
	@echo "  make test          - Run tests"
	@echo "  make clean         - Clean temporary files"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-run    - Run with Docker Compose"
	@echo "  make format        - Format code with black"
	@echo "  make lint          - Lint code with flake8"

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements.txt
	pip install black flake8 pytest-cov

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run-prod:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=app --cov-report=html

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.coverage" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf dist
	rm -rf build
	rm -rf *.egg-info

docker-build:
	docker build -t automl-engine .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

docker-logs:
	docker-compose logs -f

format:
	black app/ tests/

lint:
	flake8 app/ tests/ --max-line-length=100 --ignore=E203,W503

example:
	python example_train.py
