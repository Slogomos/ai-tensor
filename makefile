ifeq ($(OS), Windows_NT)
	TARGET = main.exe
	RUN = $(TARGET)
	RM = del /Q
else
	TARGET = main
	RUN = ./$(TARGET)
	RM = rm -f
endif

CXX = g++
CXXFLAGS = -std=c++17 -Wall -O2 -fopenmp -Iheaders
SRC = src/main.cpp
HEADERS = $(wildcard headers/*.h)

TEST_SRC = tests/gradcheck.cpp
TEST_TARGET = gradcheck

.PHONY: all run test clean

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	$(RUN)

$(TEST_TARGET): $(TEST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(TEST_SRC) -o $(TEST_TARGET)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

clean:
	$(RM) $(TARGET) $(TEST_TARGET)
