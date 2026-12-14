#include "knn.h"
#include "knnio.h"

#include <inttypes.h>
#include <math.h>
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

    const char *input_file = argv[1];
    const char *output_file = argv[2];

    int64_t n = 0;
    int64_t d = 0;
    int64_t first = 0;
    int64_t m = 0;

    double *X = NULL;
    knn_list_t *knn = NULL;
    int64_t *idx = NULL;
    double *dist = NULL;

    int exit_code = EXIT_FAILURE;

    /* Read the entire dataset using one process. */
    if (read_share(input_file, 0, 1,
                   &n, &d, &first, &m, &X) != 0) {
        fprintf(stderr, "Error: could not read input dataset.\n");
        goto cleanup;
    }

    if (X == NULL || n <= KNN_K || d <= 0 ||
        first != 0 || m != n) {
        fprintf(stderr, "Error: invalid dataset dimensions.\n");
        goto cleanup;
    }

    /* Check allocation sizes for integer overflow. */
    if ((uint64_t)n > SIZE_MAX / sizeof(knn_list_t) ||
        (uint64_t)n > SIZE_MAX / KNN_K / sizeof(int64_t) ||
        (uint64_t)n > SIZE_MAX / KNN_K / sizeof(double)) {
        fprintf(stderr, "Error: dataset is too large.\n");
        goto cleanup;
    }

    size_t list_count = (size_t)n;
    size_t result_count = list_count * KNN_K;

    /* Allocate the result structures. */
    knn = malloc(list_count * sizeof(*knn));
    idx = malloc(result_count * sizeof(*idx));
    dist = malloc(result_count * sizeof(*dist));

    if (knn == NULL || idx == NULL || dist == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        goto cleanup;
    }

    printf("Dataset: n = %" PRId64 ", d = %" PRId64 "\n", n, d);
    printf("Computing exact serial all-kNN (k = %d)...\n", KNN_K);

    /* Compute exact all-kNN. */
    if (knn_serial(X, n, d, knn) != 0) {
        fprintf(stderr, "Error: serial kNN computation failed.\n");
        goto cleanup;
    }

    /* Convert squared distances to ordinary distances. */
    for (int64_t i = 0; i < n; i++) {
        for (int j = 0; j < KNN_K; j++) {
            size_t pos = (size_t)i * KNN_K + (size_t)j;

            if (knn[i].idx[j] < 0 ||
                !isfinite(knn[i].dist2[j])) {
                fprintf(stderr,
                        "Error: incomplete kNN result at point %" PRId64 ".\n",
                        i);
                goto cleanup;
            }

            idx[pos] = knn[i].idx[j];
            dist[pos] = sqrt(knn[i].dist2[j]);
        }
    }

    /* Write the results in MATLAB format. */
    if (write_knn(output_file, n, KNN_K, idx, dist) != 0) {
        fprintf(stderr, "Error: could not write output file.\n");
        goto cleanup;
    }

    printf("Results written to: %s\n", output_file);

    exit_code = EXIT_SUCCESS;

cleanup:
    free(X);
    free(knn);
    free(idx);
    free(dist);

    return exit_code;
}
