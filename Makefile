JOBS ?= $(shell nproc 2>/dev/null || echo 4)
CMAKE ?= cmake
CTEST ?= ctest
CMAKE_EXTRA_ARGS ?=

BUILD_DIR := build
RELEASE_DIR := build-release
ASAN_DIR := build-asan
TSAN_DIR := build-tsan
ARM64_DIR := build-arm64

.PHONY: all build release test asan tsan cross-arm64 bench clean help

all: build

help:
	@echo "EdgeInferServer Makefile targets:"
	@echo "  make build        - Configure & build (RelWithDebInfo) in $(BUILD_DIR)/"
	@echo "  make release      - Configure & build (Release) in $(RELEASE_DIR)/"
	@echo "  make test         - Build and run unit/integration tests via ctest"
	@echo "  make asan         - Build and test with AddressSanitizer + UBSan"
	@echo "  make tsan         - Build and test with ThreadSanitizer"
	@echo "  make cross-arm64  - Cross-compile for ARM64 Linux and verify ELF"
	@echo "  make bench        - Build Release and run TCP + UDS benchmark script"
	@echo "  make clean        - Remove all build directories"
	@echo ""
	@echo "Optional overrides: JOBS=8 CMAKE_EXTRA_ARGS='-DEDGE_INFER_ENABLE_TRT=ON -DTRT_ROOT=/opt/TensorRT'"

build:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=RelWithDebInfo $(CMAKE_EXTRA_ARGS)
	$(CMAKE) --build $(BUILD_DIR) -j$(JOBS)

release:
	$(CMAKE) -S . -B $(RELEASE_DIR) -DCMAKE_BUILD_TYPE=Release $(CMAKE_EXTRA_ARGS)
	$(CMAKE) --build $(RELEASE_DIR) -j$(JOBS)

test: build
	$(CTEST) --test-dir $(BUILD_DIR) --output-on-failure

asan:
	$(CMAKE) -S . -B $(ASAN_DIR) -DCMAKE_BUILD_TYPE=Debug -DEDGE_INFER_ENABLE_ASAN=ON $(CMAKE_EXTRA_ARGS)
	$(CMAKE) --build $(ASAN_DIR) -j$(JOBS)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
		$(CTEST) --test-dir $(ASAN_DIR) --output-on-failure

tsan:
	$(CMAKE) -S . -B $(TSAN_DIR) -DCMAKE_BUILD_TYPE=RelWithDebInfo -DEDGE_INFER_ENABLE_TSAN=ON $(CMAKE_EXTRA_ARGS)
	$(CMAKE) --build $(TSAN_DIR) -j$(JOBS)
	@if command -v setarch >/dev/null 2>&1; then \
		TSAN_OPTIONS=halt_on_error=1 setarch $$(uname -m) -R $(CTEST) --test-dir $(TSAN_DIR) --output-on-failure; \
	else \
		TSAN_OPTIONS=halt_on_error=1 $(CTEST) --test-dir $(TSAN_DIR) --output-on-failure; \
	fi

cross-arm64:
	bash scripts/run_cross_build.sh $(ARM64_DIR)

bench: release
	bash scripts/run_bench.sh --build-dir $(RELEASE_DIR)

clean:
	rm -rf $(BUILD_DIR) $(RELEASE_DIR) $(ASAN_DIR) $(TSAN_DIR) $(ARM64_DIR)
