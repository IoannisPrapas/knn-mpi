#include "knn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_N 137
#define TEST_D 65


static int compare_results(
    const knn_list_t *actual,
    const knn_list_t *expected,
    int64_t n,
    const char *description
) {
    for (int64_t i = 0; i < n; i++) {
        if (!knn_list_is_full(&actual[i])) {
            fprintf(stderr,
                    "%s: incomplete list for point %lld\n",
                    description, (long long)i);
            return -1;
        }

        for (int k = 0; k < KNN_K; k++) {
            double a = actual[i].dist2[k];
            double e = expected[i].dist2[k];

            double tolerance =
                1e-12 * fmax(1.0, fabs(e));

            if (actual[i].idx[k] != expected[i].idx[k] ||
                !isfinite(a) ||
                fabs(a - e) > tolerance) {

                fprintf(stderr,
                        "%s: mismatch at point %lld, neighbor %d\n",
                        description, (long long)i, k);
                return -1;
            }
        }
    }

    printf("PASS: %s\n", description);
    return 0;
}


static int initialize_data(double *X) {
    for (int64_t i = 0; i < TEST_N; i++) {
        for (int64_t j = 0; j < TEST_D; j++) {
            int value = (int)(
                (i * 17 + j * 11 + (i * j) % 29) % 1000
            ) - 500;

            X[(size_t)i * TEST_D + j] =
                (double)value / 8.0;
        }
    }

    /*
     * Introduce duplicate points to test zero distances
     * and deterministic tie-breaking.
     */
    memcpy(
        X + TEST_D,
        X,
        TEST_D * sizeof(double)
    );

    memcpy(
        X + (size_t)100 * TEST_D,
        X + (size_t)99 * TEST_D,
        TEST_D * sizeof(double)
    );

    return 0;
}


static int test_single_block(
    const double *X,
    const knn_list_t *expected
) {
    knn_list_t *actual =
        malloc(TEST_N * sizeof(*actual));

    if (actual == NULL) {
        return -1;
    }

    for (int64_t i = 0; i < TEST_N; i++) {
        knn_list_init(&actual[i]);
    }

    int rc = knn_update_symmetric_block_blas(
        X, 0, TEST_N,
        X, 0, TEST_N,
        TEST_N, TEST_D,
        actual
    );

    if (rc != 0) {
        fprintf(stderr, "Single-block symmetric BLAS failed.\n");
        free(actual);
        return -1;
    }

    rc = compare_results(
        actual, expected, TEST_N,
        "Single-block symmetric BLAS (DSYRK/DGEMM)"
    );

    free(actual);
    return rc;
}


static int test_multiple_blocks(
    const double *X,
    const knn_list_t *expected
) {
    const int64_t boundaries[] = {0, 37, 91, TEST_N};
    const int blocks = 3;

    knn_list_t *actual =
        malloc(TEST_N * sizeof(*actual));

    if (actual == NULL) {
        return -1;
    }

    for (int64_t i = 0; i < TEST_N; i++) {
        knn_list_init(&actual[i]);
    }

    /*
     * Visit only the upper triangle of block pairs.
     * Each cross-block distance is calculated once.
     * Both endpoint lists are updated by the BLAS function.
     */
    for (int a = 0; a < blocks; a++) {
        int64_t first_a = boundaries[a];
        int64_t count_a = boundaries[a + 1] - first_a;

        const double *block_a =
            X + (size_t)first_a * TEST_D;

        for (int b = a; b < blocks; b++) {
            int64_t first_b = boundaries[b];
            int64_t count_b = boundaries[b + 1] - first_b;

            const double *block_b =
                X + (size_t)first_b * TEST_D;

            int rc = knn_update_symmetric_block_blas(
                block_a,
                first_a,
                count_a,
                block_b,
                first_b,
                count_b,
                TEST_N,
                TEST_D,
                actual
            );

            if (rc != 0) {
                fprintf(stderr,
                        "Symmetric BLAS failed for blocks %d,%d.\n",
                        a, b);
                free(actual);
                return -1;
            }
        }
    }

    int rc = compare_results(
        actual, expected, TEST_N,
        "Three-block symmetric BLAS (DGEMM)"
    );

    free(actual);
    return rc;
}


int main(void) {
    double *X =
        malloc((size_t)TEST_N * TEST_D * sizeof(double));

    knn_list_t *expected =
        malloc(TEST_N * sizeof(*expected));

    if (X == NULL || expected == NULL) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(X);
        free(expected);
        return EXIT_FAILURE;
    }

    initialize_data(X);

    if (knn_serial(X, TEST_N, TEST_D, expected) != 0) {
        fprintf(stderr, "Serial reference failed.\n");
        free(X);
        free(expected);
        return EXIT_FAILURE;
    }

    if (test_single_block(X, expected) != 0 ||
        test_multiple_blocks(X, expected) != 0) {
        fprintf(stderr, "Symmetric BLAS tests failed.\n");
        free(X);
        free(expected);
        return EXIT_FAILURE;
    }

    printf("All symmetric BLAS tests passed.\n");

    free(X);
    free(expected);

    return EXIT_SUCCESS;
}
