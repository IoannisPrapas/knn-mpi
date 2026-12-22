#include "knn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


/*
 * Compare the BLAS implementation against the serial reference.
 *
 * Queries and candidates are deliberately divided into
 * different block sizes to test block boundaries.
 */
static int test_case(
    const double *X,
    int64_t n,
    int64_t d,
    const char *description
) {
    knn_list_t *expected = malloc((size_t)n * sizeof(*expected));
    knn_list_t *actual = malloc((size_t)n * sizeof(*actual));

    if (expected == NULL || actual == NULL) {
        free(expected);
        free(actual);
        return -1;
    }

    if (knn_serial(X, n, d, expected) != 0) {
        fprintf(stderr, "Serial reference failed.\n");
        free(expected);
        free(actual);
        return -1;
    }

    for (int64_t i = 0; i < n; i++) {
        knn_list_init(&actual[i]);
    }

    /* Query blocks contain at most 5 points. */
    for (int64_t q = 0; q < n; q += 5) {
        int64_t q_count = n - q < 5 ? n - q : 5;

        /* Candidate blocks contain at most 4 points. */
        for (int64_t c = 0; c < n; c += 4) {
            int64_t c_count = n - c < 4 ? n - c : 4;

            int status = knn_update_block_blas(
                X + (size_t)q * (size_t)d,
                q,
                q_count,
                X + (size_t)c * (size_t)d,
                c,
                c_count,
                d,
                &actual[q]
            );

            if (status != 0) {
                fprintf(stderr,
                        "BLAS computation failed in test: %s\n",
                        description);

                free(expected);
                free(actual);
                return -1;
            }
        }
    }

    /* Compare all neighbor indices and squared distances. */
    for (int64_t i = 0; i < n; i++) {
        if (!knn_list_is_full(&actual[i])) {
            fprintf(stderr,
                    "%s: incomplete list for point %lld\n",
                    description,
                    (long long)i);

            free(expected);
            free(actual);
            return -1;
        }

        for (int j = 0; j < KNN_K; j++) {
            if (actual[i].idx[j] != expected[i].idx[j]) {
                fprintf(stderr,
                        "%s: index mismatch at point %lld, neighbor %d: "
                        "got %lld, expected %lld\n",
                        description,
                        (long long)i,
                        j,
                        (long long)actual[i].idx[j],
                        (long long)expected[i].idx[j]);

                free(expected);
                free(actual);
                return -1;
            }

            double a = actual[i].dist2[j];
            double e = expected[i].dist2[j];

            double tolerance = 1e-12 * fmax(1.0, fabs(e));

            if (!isfinite(a) || fabs(a - e) > tolerance) {
                fprintf(stderr,
                        "%s: distance mismatch at point %lld, neighbor %d\n",
                        description,
                        (long long)i,
                        j);

                free(expected);
                free(actual);
                return -1;
            }
        }
    }

    printf("PASS: %s (n=%lld, d=%lld)\n",
           description,
           (long long)n,
           (long long)d);

    free(expected);
    free(actual);

    return 0;
}


/* Test small coordinates, equal distances and block boundaries. */
static int test_small_dataset(void) {
    const double X[12 * 2] = {
         0.0,  0.0,
         1.0,  0.0,
         0.0,  1.0,
         1.0,  1.0,
         2.0,  0.0,
         0.0,  2.0,
         2.0,  2.0,
        -1.0,  0.0,
         0.0, -1.0,
        -1.0, -1.0,
         3.0,  0.0,
         0.0,  3.0
    };

    return test_case(X, 12, 2, "Small dataset");
}


/*
 * Test high-dimensional data with large coordinate values.
 * This stresses cancellation in the norm-dot distance formula.
 */
static int test_numerical_stability(void) {
    const int64_t n = 17;
    const int64_t d = 65;

    double *X = malloc((size_t)n * (size_t)d * sizeof(double));

    if (X == NULL) {
        return -1;
    }

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < d; j++) {
            double base = 1.0e8 + (double)j * 1000.0;
            double offset =
                (double)((i * 7 + j * 3) % 11) * 1.0e-5;

            X[(size_t)i * (size_t)d + (size_t)j] =
                base + offset;
        }
    }

    int result = test_case(
        X,
        n,
        d,
        "High-dimensional numerical stability"
    );

    free(X);

    return result;
}



static int test_tiling(void) {
    const int64_t n = 270;
    const int64_t d = 65;

    double *X = malloc((size_t)n * (size_t)d * sizeof(double));
    knn_list_t *expected = malloc((size_t)n * sizeof(knn_list_t));
    knn_list_t *actual = malloc((size_t)n * sizeof(knn_list_t));

    if (!X || !expected || !actual) {
        free(X);
        free(expected);
        free(actual);
        return -1;
    }

    /* Deterministic data with exactly representable coordinates. */
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < d; j++) {
            int value = (int)(
                (i * 37 + j * 19 + (i * j) % 23) % 1000
            ) - 500;

            X[(size_t)i * (size_t)d + (size_t)j] =
                (double)value / 8.0;
        }
    }

    if (knn_serial(X, n, d, expected) != 0) {
        fprintf(stderr, "Serial tiling reference failed.\n");
        free(X);
        free(expected);
        free(actual);
        return -1;
    }

    for (int64_t i = 0; i < n; i++) {
        knn_list_init(&actual[i]);
    }

    /*
     * One call with 270 queries and 270 candidates.
     * This exercises multiple 64x256 BLAS tiles.
     */
    if (knn_update_block_blas(
            X, 0, n,
            X, 0, n,
            d, actual
        ) != 0) {
        fprintf(stderr, "BLAS tiling computation failed.\n");
        free(X);
        free(expected);
        free(actual);
        return -1;
    }

    for (int64_t i = 0; i < n; i++) {
        if (!knn_list_is_full(&actual[i])) {
            fprintf(stderr, "Incomplete list at point %lld.\n",
                    (long long)i);
            free(X);
            free(expected);
            free(actual);
            return -1;
        }

        for (int k = 0; k < KNN_K; k++) {
            if (actual[i].idx[k] != expected[i].idx[k] ||
                fabs(actual[i].dist2[k] - expected[i].dist2[k]) >
                    1e-12 * fmax(1.0, fabs(expected[i].dist2[k]))) {

                fprintf(stderr,
                        "Tiling mismatch: point %lld, neighbor %d\n",
                        (long long)i, k);

                free(X);
                free(expected);
                free(actual);
                return -1;
            }
        }
    }

    printf("PASS: BLAS tiling (n=%lld, d=%lld)\n",
           (long long)n, (long long)d);

    free(X);
    free(expected);
    free(actual);

    return 0;
}


int main(void) {
    if (test_small_dataset() != 0) {
        fprintf(stderr, "FAIL: small dataset\n");
        return EXIT_FAILURE;
    }

    if (test_numerical_stability() != 0) {
        fprintf(stderr, "FAIL: numerical stability\n");
        return EXIT_FAILURE;
    }

    if (test_tiling() != 0) {
        fprintf(stderr, "FAIL: BLAS tiling\n");
        return EXIT_FAILURE;
    }

    printf("All BLAS kNN tests passed.\n");

    return EXIT_SUCCESS;
}
