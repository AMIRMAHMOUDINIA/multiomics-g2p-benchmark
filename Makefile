.PHONY: reproduce test clean

reproduce:
	python src/generate_demo_data.py
	python src/run_analysis.py

test:
	pytest -q

clean:
	rm -f data/demo/*.csv results/*.csv results/*.png
