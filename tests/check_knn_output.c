#include "knn.h"
#include "knnio.h"

#include <matio.h>
#include <math.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr,
                "Usage: %s <input.mat> <output.mat>\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    int64_t n, d, first, m;
    double *X = NULL;
    knn_list_t *expected = NULL;

    mat_t *file = NULL;
    matvar_t *idx_var = NULL;
    matvar_t *dist_var = NULL;

    int result = EXIT_FAILURE;

    if (read_share(argv[1], 0, 1,
                   &n, &d, &first, &m, &X) != 0) {
        fprintf(stderr, "Cannot read input dataset.\n");
        goto cleanup;
    }

    if (first != 0 || m != n || n <= KNN_K) {
        fprintf(stderr, "Invalid input dimensions.\n");
        goto cleanup;
    }

    expected = malloc((size_t)n * sizeof(*expected));

    if (expected == NULL) {
        fprintf(stderr, "Memory allocation failed.\n");
        goto cleanup;
    }

    if (knn_serial(X, n, d, expected) != 0) {
        fprintf(stderr, "Reference computation failed.\n");
        goto cleanup;
    }

    file = Mat_Open(argv[2], MAT_ACC_RDONLY);

    if (file == NULL) {
        fprintf(stderr, "Cannot open output file.\n");
        goto cleanup;
    }

    idx_var = Mat_VarRead(file, "idx");
    dist_var = Mat_VarRead(file, "dist");

    if (idx_var == NULL || dist_var == NULL) {
        fprintf(stderr, "Missing idx or dist variable.\n");
        goto cleanup;
    }

    if (idx_var->class_type != MAT_C_DOUBLE ||
        dist_var->class_type != MAT_C_DOUBLE ||
        idx_var->rank != 2 ||
        dist_var->rank != 2 ||
        idx_var->dims[0] != (size_t)n ||
        idx_var->dims[1] != KNN_K ||
        dist_var->dims[0] != (size_t)n ||
        dist_var->dims[1] != KNN_K ||
        idx_var->data == NULL ||
        dist_var->data == NULL) {
        fprintf(stderr, "Invalid output dimensions or types.\n");
        goto cleanup;
    }

    const double *stored_idx = (const double *)idx_var->data;
    const double *stored_dist = (const double *)dist_var->data;

    for (int64_t i = 0; i < n; i++) {
        for (int j = 0; j < KNN_K; j++) {
            size_t pos = (size_t)j * (size_t)n + (size_t)i;

            double actual_idx = stored_idx[pos];
            double actual_dist = stored_dist[pos];

            double expected_idx = (double)(expected[i].idx[j] + 1);
            double expected_dist = sqrt(expected[i].dist2[j]);

            if (!isfinite(actual_idx) ||
                actual_idx != expected_idx) {
                fprintf(stderr,
                        "Index mismatch at point %" PRId64
                        ", neighbor %d: got %.0f, expected %.0f\n",
                        i, j, actual_idx, expected_idx);
                goto cleanup;
            }

            double tolerance = 1e-12 * fmax(1.0, expected_dist);

            if (!isfinite(actual_dist) ||
                fabs(actual_dist - expected_dist) > tolerance) {
                fprintf(stderr,
                        "Distance mismatch at point %" PRId64
                        ", neighbor %d\n",
                        i, j);
                goto cleanup;
            }
        }
    }

    printf("Output validation passed for %" PRId64
           " points (k = %d).\n", n, KNN_K);

    result = EXIT_SUCCESS;

cleanup:
    free(X);
    free(expected);

    if (idx_var != NULL) Mat_VarFree(idx_var);
    if (dist_var != NULL) Mat_VarFree(dist_var);
    if (file != NULL) Mat_Close(file);

    return result;
}
