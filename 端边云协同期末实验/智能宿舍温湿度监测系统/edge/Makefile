CXXFLAGS ?= -O3 -Wall -Wextra -pedantic
# The Atlas image's GCC 7.5 lacks the Cortex-A55 target name.
# GCC versions with A55 support can use ATLAS_CPU_FLAGS=-mcpu=cortex-a55.
ATLAS_CPU_FLAGS ?= -march=armv8-a+simd -mtune=cortex-a53

benchmark: benchmark.cpp Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -pthread $(LDFLAGS) -o $@ $< $(LDLIBS)

benchmark-atlas: benchmark.cpp Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -pthread $(ATLAS_CPU_FLAGS) \
		-flto -fno-tree-vectorize -ffp-contract=off -DBENCHMARK_ATLAS \
		$(LDFLAGS) -o $@ $< $(LDLIBS)
