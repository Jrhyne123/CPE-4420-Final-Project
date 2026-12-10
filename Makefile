CXX := g++

TARGETS := reference_implementation vectorized no_barrier combined comparison

CXXFLAGS := -std=c++17 -Wall -Wextra -Wpedantic -O3 -pthread
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

.PHONY: all clean

all: $(TARGETS) $(ASSEMBLY)

reference_implementation: reference_implementation.cpp edge_detection.h
	$(RM) reference-report.txt
	$(CXX) $(CXXFLAGS) -march=native $(OPENCV_CFLAGS) -fopt-info-vec-all=reference-report.txt reference_implementation.cpp -o $@ $(OPENCV_LIBS)

vectorized: vectorized.cpp edge_detection.h
	$(RM) vectorization-report.txt
	$(CXX) $(CXXFLAGS) -march=native $(OPENCV_CFLAGS) -fopt-info-vec-all=vectorization-report.txt vectorized.cpp -o $@ $(OPENCV_LIBS)

no_barrier: no_barrier.cpp edge_detection.h
	$(RM) no-barrier-report.txt
	$(CXX) $(CXXFLAGS) -march=native $(OPENCV_CFLAGS) -fopt-info-vec-all=no-barrier-report.txt no_barrier.cpp -o $@ $(OPENCV_LIBS)

combined: combined.cpp no_barrier.cpp edge_detection.h
	$(RM) combined-report.txt
	$(CXX) $(CXXFLAGS) -march=native $(OPENCV_CFLAGS) -fopt-info-vec-all=combined-report.txt combined.cpp -o $@ $(OPENCV_LIBS)

comparison: comparison.cpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) comparison.cpp -o $@ $(OPENCV_LIBS)

clean:
	$(RM) $(TARGETS) $(ASSEMBLY) vectorization-report.txt reference-report.txt no-barrier-report.txt combined-report.txt
