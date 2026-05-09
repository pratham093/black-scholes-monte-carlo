CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic

BIN_DIR := bin
TARGET  := $(BIN_DIR)/options_pricer
SRC     := main.cpp
HEADERS := black_scholes.hpp monte_carlo.hpp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BIN_DIR)
