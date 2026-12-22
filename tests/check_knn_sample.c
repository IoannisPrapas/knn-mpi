#include "knn.h"
#include "knnio.h"

#include <matio.h>
#include <math.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLE_COUNT 16

static int parse_u64_decimal(const char *text, uint64_t *value) {
    if (text == NULL || *text == '\0') return -1;

    uint64_t result = 0;

    for (const char *p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return -1;

        uint64_t digit = (uint64_t)(*p - '0');

        if (result > (UINT64_MAX - digit) / 10) return -1;

        result = result * 10 + digit;
    }

    *value = result;
    return 0;
}


static int validate_samples(
    const double *X,
    int64_t n,
    int64_t d,
    const double *stored_idx,
    const double *stored_dist
) {
    for (int s = 0; s < SAMPLE_COUNT; s++) {
        int64_t q = (int64_t)s * (n - 1) /
                    (SAMPLE_COUNT - 1);

        knn_list_t expected;
        knn_list_init(&expected);

        const double *query =
            X + (size_t)q * (size_t)d;

        /* Independent exact computation for this query. */
        for (int64_t j = 0; j < n; j++) {
            if (j == q) continue;

            const double *candidate =
                X + (size_t)j * (size_t)d;

            double dist2 = knn_distance_squared(
                query, candidate, d
            );

            if (!isfinite(dist2) ||
                knn_list_insert(&expected, j, dist2) < 0) {
                return -1;
            }
        }

        if (!knn_list_is_full(&expected)) {
            return -1;
        }

        for (int k = 0; k < KNN_K; k++) {
            size_t pos =
                (size_t)k * (size_t)n + (size_t)q;

            double idx_value = stored_idx[pos];
            double actual_dist = stored_dist[pos];

            if (!isfinite(idx_value) ||
                idx_value < 1.0 ||
                idx_value > (double)n ||
                floor(idx_value) != idx_value) {
                return -1;
            }

            int64_t actual_idx = (int64_t)idx_value - 1;

            if (actual_idx == q) {
                return -1;
            }

            if (actual_idx != expected.idx[k]) {
                fprintf(stderr,
                        "Neighbor index mismatch: point %lld, neighbor %d\n",
                        (long long)q, k);
                return -1;
            }

            double recomputed2 = knn_distance_squared(
                query,
                X + (size_t)actual_idx * (size_t)d,
                d
            );

            if (!isfinite(actual_dist) ||
                actual_dist < 0.0 ||
                !isfinite(recomputed2)) {
                return -1;
            }

            double recomputed_dist = sqrt(recomputed2);
            double expected_dist = sqrt(expected.dist2[k]);

            double tolerance =
                1e-12 * fmax(1.0, expected_dist);

            /*
             * Any neighbor with the correct kth distance is
             * accepted, including valid equal-distance ties.
             */
            if (fabs(actual_dist - recomputed_dist) > tolerance ||
                fabs(actual_dist - expected_dist) > tolerance) {
                fprintf(stderr,
                        "Sample mismatch: point %" PRId64
                        ", neighbor %d\n", q, k);
                return -1;
            }
        }

        printf("PASS: sampled point %" PRId64 "\n", q);
    }

    return 0;
}


int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr,
                "Usage: %s <input.mat|personal> <output.mat>\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    int64_t n, d, first, m;
    double *X = NULL;

    mat_t *file = NULL;
    matvar_t *idx_var = NULL;
    matvar_t *dist_var = NULL;

    int result = EXIT_FAILURE;

    if (strcmp(argv[1], "personal") == 0) {
        uint64_t aem = 0;
        const char *aem_text = getenv("KNN_AEM");

        if (parse_u64_decimal(aem_text, &aem) != 0) {
            fprintf(stderr, "Invalid or missing KNN_AEM.\n");
            goto cleanup;
        }

        n = INT64_C(1) << 19;
        d = 64;
        first = 0;
        m = n;

        X = personal_share(aem, n, d, first, m);

        if (X == NULL) {
            fprintf(stderr, "Cannot generate personal dataset.\n");
            goto cleanup;
        }
    } else if (read_share(argv[1], 0, 1,
                          &n, &d, &first, &m, &X) != 0) {
        fprintf(stderr, "Cannot read input dataset.\n");
        goto cleanup;
    }

    if (first != 0 || m != n || n < SAMPLE_COUNT ||
        d <= 0 || n <= KNN_K) {
        fprintf(stderr, "Invalid input dimensions.\n");
        goto cleanup;
    }

    file = Mat_Open(argv[2], MAT_ACC_RDONLY);

    if (file == NULL) {
        fprintf(stderr, "Cannot open output file.\n");
        goto cleanup;
    }

    idx_var = Mat_VarRead(file, "idx");
    dist_var = Mat_VarRead(file, "dist");

    if (idx_var == NULL || dist_var == NULL ||
        idx_var->class_type != MAT_C_DOUBLE ||
        dist_var->class_type != MAT_C_DOUBLE ||
        idx_var->rank != 2 || dist_var->rank != 2 ||
        idx_var->dims[0] != (size_t)n ||
        idx_var->dims[1] != KNN_K ||
        dist_var->dims[0] != (size_t)n ||
        dist_var->dims[1] != KNN_K ||
        idx_var->data == NULL || dist_var->data == NULL) {
        fprintf(stderr, "Invalid output dimensions or types.\n");
        goto cleanup;
    }

    const double *idx = idx_var->data;
    const double *dist = dist_var->data;

    /* Validate structure for every point. */
    for (int64_t i = 0; i < n; i++) {
        double previous = -1.0;

        for (int k = 0; k < KNN_K; k++) {
            size_t pos =
                (size_t)k * (size_t)n + (size_t)i;

            double index = idx[pos];
            double distance = dist[pos];

            if (!isfinite(index) ||
                index < 1.0 ||
                index > (double)n ||
                floor(index) != index ||
                (int64_t)index - 1 == i ||
                !isfinite(distance) ||
                distance < 0.0 ||
                distance < previous) {
                fprintf(stderr,
                        "Invalid output at point %" PRId64
                        ", neighbor %d\n", i, k);
                goto cleanup;
            }

            for (int j = 0; j < k; j++) {
                size_t previous_pos =
                    (size_t)j * (size_t)n + (size_t)i;

                if (idx[previous_pos] == index) {
                    fprintf(stderr,
                            "Duplicate neighbor at point %" PRId64 "\n",
                            i);
                    goto cleanup;
                }
            }

            previous = distance;
        }
    }

    printf("PASS: structural validation for %" PRId64 " points\n", n);

    if (validate_samples(X, n, d, idx, dist) != 0) {
        fprintf(stderr, "Sample validation failed.\n");
        goto cleanup;
    }

    printf("PASS: exact validation of %d sampled points\n",
           SAMPLE_COUNT);

    result = EXIT_SUCCESS;

cleanup:
    free(X);

    if (idx_var != NULL) Mat_VarFree(idx_var);
    if (dist_var != NULL) Mat_VarFree(dist_var);
    if (file != NULL) Mat_Close(file);

    return result;
}
