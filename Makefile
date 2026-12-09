CXX := clang++
CXXFLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
LDFLAGS := -shared -framework Metal -framework Foundation

TARGET := build/libinkling_metal.dylib
SOURCES := src/engine.mm src/c_api.h src/safetensors.hpp

.PHONY: all clean

all: $(TARGET)

build:
	mkdir -p build

$(TARGET): $(SOURCES) | build
	$(CXX) $(CXXFLAGS) -x objective-c++ src/engine.mm $(LDFLAGS) -o $@

clean:
	rm -rf build
