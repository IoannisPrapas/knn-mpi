CC = mpicc

CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude -Istarter

MATIO_LIBS = -lmatio -lhdf5
OPENBLAS_LIBS = -lopenblas
MATH_LIBS = -lm

BUILD_DIR = build

.PHONY: all serial mpi-part1 mpi-part2 mpi-part3 mpi-overlap
.PHONY: test test-blas test-symmetric test-pair test-mpi-reduce clean

all: $(BUILD_DIR)/knn_serial \
     $(BUILD_DIR)/knn_mpi_part1 \
     $(BUILD_DIR)/knn_mpi_part2 \
     $(BUILD_DIR)/knn_mpi_part3 \
     $(BUILD_DIR)/knn_overlap \
     $(BUILD_DIR)/test_knn \
     $(BUILD_DIR)/test_knn_blas \
     $(BUILD_DIR)/test_knn_symmetric_blas \
     $(BUILD_DIR)/test_knn_pair_blas \
     $(BUILD_DIR)/test_knn_mpi_reduce \
     $(BUILD_DIR)/make_test_data \
     $(BUILD_DIR)/check_knn_output \
     $(BUILD_DIR)/check_knn_sample

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

serial: $(BUILD_DIR)/knn_serial

mpi-part1: $(BUILD_DIR)/knn_mpi_part1

mpi-part2: $(BUILD_DIR)/knn_mpi_part2

mpi-part3: $(BUILD_DIR)/knn_mpi_part3

mpi-overlap: $(BUILD_DIR)/knn_overlap

$(BUILD_DIR)/knn_serial: src/serial_main.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/serial_main.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/knn_mpi_part1: src/mpi_part1.c src/knn_blas.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mpi_part1.c src/knn_blas.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/knn_mpi_part2: src/mpi_part2.c src/knn_symmetric_blas.c src/knn_mpi_reduce.c src/knn.c starter/knnio.c include/knn.h include/knn_mpi_reduce.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mpi_part2.c src/knn_symmetric_blas.c src/knn_mpi_reduce.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/knn_mpi_part3: src/mpi_part3.c src/knn_blas.c src/knn_pair_blas.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mpi_part3.c src/knn_blas.c src/knn_pair_blas.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/knn_overlap: src/mpi_overlap.c src/knn_blas.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mpi_overlap.c src/knn_blas.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn_pair_blas: tests/test_knn_pair_blas.c src/knn_pair_blas.c src/knn.c include/knn.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn_pair_blas.c src/knn_pair_blas.c src/knn.c $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn: tests/test_knn.c src/knn.c include/knn.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn.c src/knn.c $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn_blas: tests/test_knn_blas.c src/knn_blas.c src/knn.c include/knn.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn_blas.c src/knn_blas.c src/knn.c $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn_symmetric_blas: tests/test_knn_symmetric_blas.c src/knn_symmetric_blas.c src/knn.c include/knn.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn_symmetric_blas.c src/knn_symmetric_blas.c src/knn.c $(OPENBLAS_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn_mpi_reduce: tests/test_knn_mpi_reduce.c src/knn_mpi_reduce.c src/knn.c include/knn.h include/knn_mpi_reduce.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn_mpi_reduce.c src/knn_mpi_reduce.c src/knn.c $(MATH_LIBS) -o $@

$(BUILD_DIR)/make_test_data: tests/make_test_data.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/make_test_data.c $(MATIO_LIBS) -o $@

$(BUILD_DIR)/check_knn_output: tests/check_knn_output.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/check_knn_output.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/check_knn_sample: tests/check_knn_sample.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/check_knn_sample.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(MATH_LIBS) -o $@

test: $(BUILD_DIR)/test_knn $(BUILD_DIR)/test_knn_blas $(BUILD_DIR)/test_knn_symmetric_blas $(BUILD_DIR)/test_knn_pair_blas
	$(BUILD_DIR)/test_knn
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_blas
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_symmetric_blas
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_pair_blas

test-blas: $(BUILD_DIR)/test_knn_blas
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_blas

test-symmetric: $(BUILD_DIR)/test_knn_symmetric_blas
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_symmetric_blas

test-pair: $(BUILD_DIR)/test_knn_pair_blas
	OPENBLAS_NUM_THREADS=1 $(BUILD_DIR)/test_knn_pair_blas

test-mpi-reduce: $(BUILD_DIR)/test_knn_mpi_reduce
	@echo "MPI reduction test built; execute it through Slurm."

clean:
	rm -rf $(BUILD_DIR)
