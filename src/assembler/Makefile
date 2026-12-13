SRC      = assembly_vscode.cpp
TARGET   = fem

CXX      = g++
EIGEN    = $(shell pkg-config --cflags eigen3 2>/dev/null || echo -I/usr/include/eigen3)
CXXFLAGS = -std=c++17 -Wall -Wextra -O2 $(EIGEN)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

# Debug build: no optimisation, debug symbols, and run-time checks for
# out-of-range memory access (useful while you are learning).
debug: $(SRC)
	$(CXX) -std=c++17 -Wall -Wextra -g -O0 -fsanitize=address,undefined $(EIGEN) $(SRC) -o $(TARGET)_debug

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(TARGET)_debug

.PHONY: run clean debug
