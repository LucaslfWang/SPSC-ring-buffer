
TARGET := a
SRC := main.cpp

all: $(TARGET)

$(TARGET):
	g++ -O3 -std=c++17 -fopenmp $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
