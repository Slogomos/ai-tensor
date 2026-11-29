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

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	$(RUN)

clean:
	$(RM) $(TARGET)
