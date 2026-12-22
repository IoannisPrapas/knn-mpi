#include "knn.h"

#include <cblas.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <stddef.h>
#include <stdlib.h>

#define QUERY_TILE 64
#define CANDIDATE_TILE 256


/*
 * Compute squared Euclidean distance directly.
 * Used to improve numerical accuracy for nearly identical points.
 */
static double direct_distance_squared(
    const double *a,
    const double *b,
    int64_t d
) {
    double sum = 0.0;

    for (int64_t j = 0; j < d; j++) {
        double diff = a[j] - b[j];
        sum += diff * diff;

        if (!isfinite(sum)) {
            return NAN;
        }
    }

    return sum;
}


int knn_update_block_blas(
    const double *queries,
    int64_t query_first,
    int64_t query_count,
    const double *candidates,
    int64_t candidate_first,
    int64_t candidate_count,
    int64_t d,
    knn_list_t *knn
) {
    if (queries == NULL ||
        candidates == NULL ||
        knn == NULL ||
        query_first < 0 ||
        candidate_first < 0 ||
        query_count <= 0 ||
        candidate_count <= 0 ||
        d <= 0 ||
        d > INT_MAX) {
        return -1;
    }

    if (query_first > INT64_MAX - query_count ||
        candidate_first > INT64_MAX - candidate_count) {
        return -1;
    }

    /*
     * Reusable workspaces for one query/candidate tile pair.
     */
    double *dot = malloc(
        (size_t)QUERY_TILE * CANDIDATE_TILE * sizeof(double)
    );

    double *query_norm = malloc(QUERY_TILE * sizeof(double));
    double *candidate_norm = malloc(CANDIDATE_TILE * sizeof(double));

    if (dot == NULL ||
        query_norm == NULL ||
        candidate_norm == NULL) {
        free(dot);
        free(query_norm);
        free(candidate_norm);
        return -1;
    }

    for (int64_t q0 = 0; q0 < query_count; q0 += QUERY_TILE) {
        int q_count = (int)(
            query_count - q0 < QUERY_TILE ?
            query_count - q0 : QUERY_TILE
        );

        const double *Q =
            queries + (size_t)q0 * (size_t)d;

        /* Calculate squared norms of the query points. */
        for (int i = 0; i < q_count; i++) {
            double norm = 0.0;
            const double *point = Q + (size_t)i * (size_t)d;

            for (int64_t j = 0; j < d; j++) {
                norm += point[j] * point[j];
            }

            if (!isfinite(norm)) {
                free(dot);
                free(query_norm);
                free(candidate_norm);
                return -1;
            }

            query_norm[i] = norm;
        }

        for (int64_t c0 = 0;
             c0 < candidate_count;
             c0 += CANDIDATE_TILE) {

            int c_count = (int)(
                candidate_count - c0 < CANDIDATE_TILE ?
                candidate_count - c0 : CANDIDATE_TILE
            );

            const double *C =
                candidates + (size_t)c0 * (size_t)d;

            /* Calculate squared norms of candidate points. */
            for (int j = 0; j < c_count; j++) {
                double norm = 0.0;
                const double *point =
                    C + (size_t)j * (size_t)d;

                for (int64_t t = 0; t < d; t++) {
                    norm += point[t] * point[t];
                }

                if (!isfinite(norm)) {
                    free(dot);
                    free(query_norm);
                    free(candidate_norm);
                    return -1;
                }

                candidate_norm[j] = norm;
            }

            /*
             * D = -2 * Q * C^T
             *
             * Squared distances are then:
             * dist2(i,j) = ||Q_i||^2 + ||C_j||^2 + D(i,j)
             */
            cblas_dgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                q_count,
                c_count,
                (int)d,
                -2.0,
                Q,
                (int)d,
                C,
                (int)d,
                0.0,
                dot,
                c_count
            );

            /* Update the top-K lists for every query point. */
            for (int i = 0; i < q_count; i++) {
                int64_t query_idx = query_first + q0 + i;

                for (int j = 0; j < c_count; j++) {
                    int64_t candidate_idx =
                        candidate_first + c0 + j;

                    /* Exclude self-neighbors. */
                    if (query_idx == candidate_idx) {
                        continue;
                    }

                    double dist2 =
                        query_norm[i] +
                        candidate_norm[j] +
                        dot[(size_t)i * (size_t)c_count + j];

                    /*
                     * The norm-dot formula can lose accuracy for
                     * nearly identical points. Recalculate these
                     * distances directly.
                     */
                    double scale =
                        query_norm[i] + candidate_norm[j];

                    if (dist2 < 0.0 ||
                        dist2 <= 64.0 * DBL_EPSILON * scale) {

                        const double *query =
                            Q + (size_t)i * (size_t)d;

                        const double *candidate =
                            C + (size_t)j * (size_t)d;

                        dist2 = direct_distance_squared(
                            query,
                            candidate,
                            d
                        );
                    }

                    if (!isfinite(dist2) || dist2 < 0.0) {
                        free(dot);
                        free(query_norm);
                        free(candidate_norm);
                        return -1;
                    }

                    if (knn_list_insert(
                            &knn[q0 + i],
                            candidate_idx,
                            dist2
                        ) < 0) {
                        free(dot);
                        free(query_norm);
                        free(candidate_norm);
                        return -1;
                    }
                }
            }
        }
    }

    free(dot);
    free(query_norm);
    free(candidate_norm);

    return 0;
}
