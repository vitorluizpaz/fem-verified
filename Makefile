IMAGE ?= fem-verified:latest

.PHONY: image test converge shell clean

image:
	docker build -t $(IMAGE) .

test: image
	docker run --rm $(IMAGE) pytest -q

converge: image
	mkdir -p results docs
	docker run --rm -v "$(PWD)/results:/app/results" -v "$(PWD)/docs:/app/docs" $(IMAGE) \
		fem-verified converge --case square --orders 1 2 \
		--start 8 --levels 4 \
		--json results/convergence.json --plot docs/convergence.png

shell: image
	docker run --rm -it -v "$(PWD)":/app $(IMAGE) bash

clean:
	rm -rf results .pytest_cache
