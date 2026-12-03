CXX       ?= g++
TARGET    ?= cadenza
ARCH      ?= native
EMBED_NET ?=

CXXFLAGS := -std=c++20 -O3 -DNDEBUG -flto -pthread \
            -DCADENZA_V2_TM -DC4_TM_SAFE \
            -DOPT_NNUE_FAST_INC -DOPT_ALIGNED_FT -DC4_FAST_SIMD \
            -DS1A_BUGFIX -DS1A_TUNE -DS1B_CORRHIST -DS1B_V2 \
            -DCADENZA_L1=1280 -DCADENZA_KING_BUCKETS=32 -DCADENZA_OUTPUT_BUCKETS=16 \
            -DFORGE_TUNE_HEADER='"spsa_params_m2_macro.h"' \
            -DFORGE_V2_TUNE_HEADER='"spsa_v2_params_m2_macro.h"' \
            -DCADENZA_ID_NAME='"Cadenza 4.2"' \
            -Isrc -Isrc/syzygy

ifneq ($(EMBED_NET),)
  CXXFLAGS += -DCADENZA_EMBED_NET='"$(EMBED_NET)"'
endif

ifeq ($(ARCH),native)
  CXXFLAGS += -march=native
  ifneq ($(filter x86_64 amd64,$(shell uname -m 2>/dev/null)),)
    CXXFLAGS += -DOPT_PEXT
  endif
else ifeq ($(ARCH),avxvnni)
  CXXFLAGS += -march=haswell -mavxvnni -mtune=generic -DOPT_PEXT
else ifeq ($(ARCH),avx2)
  CXXFLAGS += -march=haswell -mtune=generic -DOPT_PEXT
else ifeq ($(ARCH),avx2-nopext)
  CXXFLAGS += -march=haswell -mtune=generic
else ifeq ($(ARCH),portable)
  CXXFLAGS +=
endif

SRCS := src/bitboard.cpp src/main.cpp src/movegen.cpp src/movepick.cpp \
        src/nnue_v2.cpp src/position.cpp src/search.cpp src/syzygy.cpp \
        src/syzygy/tbprobe.cpp src/timeman.cpp src/tt.cpp src/uci.cpp

.PHONY: all verify clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

verify: $(SRCS)
	$(CXX) $(filter-out -O3 -DNDEBUG -flto,$(CXXFLAGS)) -O2 -g $(SRCS) -o $(TARGET)-verify

clean:
	rm -f $(TARGET) $(TARGET)-verify $(TARGET).exe
