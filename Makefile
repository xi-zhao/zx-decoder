CXX ?= g++
PYTHON ?= python3
BUILD := build
OUT := src/phase11/build
FLAGS := -std=c++20 -O3 -march=native -ffp-contract=off -pthread -fPIC -Inative/feed
KERNELS := ensemble greedy_descent information_set lane_bp osd_search pivot_cost free7
OBJECTS := $(addprefix $(BUILD)/,$(addsuffix .o,$(KERNELS)))
LIBS := $(addprefix $(OUT)/,bb288.so reduced.so clocks11.so)
.PHONY: all prepare test demo
all: $(LIBS)

$(BUILD) $(OUT):
	mkdir -p $@

$(BUILD)/%.o: native/feed/%.cpp $(wildcard native/feed/*.hpp) | $(BUILD)
	$(CXX) $(FLAGS) -c $< -o $@

$(OUT)/bb288.so: native/bridge11.cpp $(OBJECTS) | $(OUT)
	$(CXX) $(FLAGS) -shared $^ -o $@

$(OUT)/reduced.so: native/reduced11.cpp $(OBJECTS) | $(OUT)
	$(CXX) $(FLAGS) -shared $^ -o $@

$(OUT)/clocks11.so: native/moments.cpp | $(OUT)
	$(CXX) $(FLAGS) -shared $< -o $@

prepare:
	$(PYTHON) prepare.py

test:
	$(PYTHON) -m unittest discover -s tests -v

demo: all prepare
	$(PYTHON) decode.py --demo --limit 3
