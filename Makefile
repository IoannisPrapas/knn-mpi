CC = mpicc

CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude -Istarter

MATIO_LIBS = -lmatio -lhdf5
MATH_LIBS = -lm

BUILD_DIR = build

.PHONY: all serial test clean

all: $(BUILD_DIR)/knn_serial \
     $(BUILD_DIR)/test_knn \
     $(BUILD_DIR)/make_test_data \
     $(BUILD_DIR)/check_knn_output

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

serial: $(BUILD_DIR)/knn_serial

$(BUILD_DIR)/knn_serial: src/serial_main.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/serial_main.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(MATH_LIBS) -o $@

$(BUILD_DIR)/test_knn: tests/test_knn.c src/knn.c include/knn.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_knn.c src/knn.c $(MATH_LIBS) -o $@

$(BUILD_DIR)/make_test_data: tests/make_test_data.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/make_test_data.c $(MATIO_LIBS) -o $@

$(BUILD_DIR)/check_knn_output: tests/check_knn_output.c src/knn.c starter/knnio.c include/knn.h starter/knnio.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/check_knn_output.c src/knn.c starter/knnio.c $(MATIO_LIBS) $(MATH_LIBS) -o $@

test: $(BUILD_DIR)/test_knn
	$(BUILD_DIR)/test_knn

clean:
	rm -rf $(BUILD_DIR)
