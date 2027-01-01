# Cadenza 6.   make = fast development build + checked build (asserts on), compiled in parallel, only what changed.
# ./package_cadenza.sh VERSION makes the release builds (speed profile, all checks).
VERSION ?= 6.0-dev
NET     ?= $(CURDIR)/models/cadenza60.c6
CXX     ?= g++
D       ?= build
ARCH    ?= -march=native
S = $(wildcard src/*.cpp) src/syzygy/tbprobe.cpp
C = -std=c++20 -pthread -Wall -Wextra -Wno-unused-parameter -DOPT_PEXT '-DFORGE_TUNE_HEADER="spsa_params_v5_macro.h"' '-DFORGE_V2_TUNE_HEADER="spsa_v2_params_v5_macro.h"' -Isrc -Isrc/syzygy $(EMBED)
EMBED = $(if $(wildcard $(NET)),'-DCADENZA_EMBED_NET="$(NET)"')
FAST  = -O3 -DNDEBUG $(ARCH) $(X)
CHECK = -O2 -g $(ARCH) $(Y)
all: $(D)/cadenza $(D)/cadenza-verify
$(D)/cadenza: $(patsubst src/%.cpp,$(D)/r/%.o,$(S)) ; $(CXX) $(FAST) -pthread $^ -o $@
$(D)/cadenza-verify: $(patsubst src/%.cpp,$(D)/v/%.o,$(S)) ; $(CXX) -pthread $^ -o $@
$(D)/r/%.o: src/%.cpp ; @mkdir -p $(dir $@); $(CXX) $(FAST) $(C) '-DCADENZA_ID_NAME="Cadenza $(VERSION)"' -MMD -c $< -o $@
$(D)/v/%.o: src/%.cpp ; @mkdir -p $(dir $@); $(CXX) $(CHECK) $(C) '-DCADENZA_ID_NAME="Cadenza $(VERSION) Verify"' -MMD -c $< -o $@
$(D)/r/c6_eval.o $(D)/v/c6_eval.o: $(wildcard $(NET))
clean: ; rm -rf $(D)
.PHONY: all clean
-include $(wildcard $(D)/r/*.d $(D)/v/*.d)
