#include "knn.h"

#include <cblas.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define PAIR_TILE 64


static double pair_direct_distance(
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


static int pair_calculate_norms(
    const double *block,
    int count,
    int64_t d,
    double *norms
) {
    for (int i = 0; i < count; i++) {
        const double *point =
            block + (size_t)i * (size_t)d;

        double norm = 0.0;

        for (int64_t j = 0; j < d; j++) {
            norm += point[j] * point[j];
        }

        if (!isfinite(norm)) {
            return -1;
        }

        norms[i] = norm;
    }

    return 0;
}


/*
 * Update the two endpoint lists using one calculated distance.
 */
static int pair_update(
    const double *point_a,
    int64_t index_a,
    knn_list_t *list_a,
    double norm_a,
    const double *point_b,
    int64_t index_b,
    knn_list_t *list_b,
    double norm_b,
    double dot_product,
    int64_t d
) {
    if (index_a == index_b) {
        return 0;
    }

    double scale = norm_a + norm_b;
    double dist2 = scale + dot_product;

    if (!isfinite(scale) || !isfinite(dist2)) {
        return -1;
    }

    /*
     * Recalculate distances vulnerable to cancellation.
     */
    if (dist2 < 0.0 ||
        dist2 <= 64.0 * DBL_EPSILON * scale) {

        dist2 = pair_direct_distance(
            point_a, point_b, d
        );
    }

    if (!isfinite(dist2) || dist2 < 0.0) {
        return -1;
    }

    if (knn_list_insert(
            list_a, index_b, dist2
        ) < 0) {
        return -1;
    }

    if (knn_list_insert(
            list_b, index_a, dist2
        ) < 0) {
        return -1;
    }

    return 0;
}


int knn_update_symmetric_pair_blocks_blas(
    const double *block_a,
    int64_t first_a,
    int64_t count_a,
    knn_list_t *knn_a,
    const double *block_b,
    int64_t first_b,
    int64_t count_b,
    knn_list_t *knn_b,
    int64_t d
) {
    if (block_a == NULL ||
        block_b == NULL ||
        knn_a == NULL ||
        knn_b == NULL ||
        first_a < 0 ||
        first_b < 0 ||
        count_a <= 0 ||
        count_b <= 0 ||
        d <= 0 ||
        d > INT_MAX) {
        return -1;
    }

    if (first_a > INT64_MAX - count_a ||
        first_b > INT64_MAX - count_b) {
        return -1;
    }

    if ((uint64_t)count_a >
            SIZE_MAX / sizeof(double) / (size_t)d ||
        (uint64_t)count_b >
            SIZE_MAX / sizeof(double) / (size_t)d) {
        return -1;
    }

    int same_block =
        first_a == first_b && count_a == count_b;

    int64_t end_a = first_a + count_a;
    int64_t end_b = first_b + count_b;

    /*
     * Identical global ranges must use the same point and
     * kNN arrays. Partially overlapping ranges are invalid.
     */
    if (same_block) {
        if (block_a != block_b || knn_a != knn_b) {
            return -1;
        }
    } else if (first_a < end_b && first_b < end_a) {
        return -1;
    }

    double dot[PAIR_TILE * PAIR_TILE];
    double norm_a[PAIR_TILE];
    double norm_b[PAIR_TILE];

    /*
     * Case 1: intra-block computation.
     * Only the upper triangle is calculated.
     */
    if (same_block) {
        for (int64_t a0 = 0; a0 < count_a;
             a0 += PAIR_TILE) {

            int na = (int)(
                count_a - a0 < PAIR_TILE ?
                count_a - a0 : PAIR_TILE
            );

            const double *A =
                block_a + (size_t)a0 * (size_t)d;

            if (pair_calculate_norms(
                    A, na, d, norm_a) != 0) {
                return -1;
            }

            cblas_dsyrk(
                CblasRowMajor,
                CblasUpper,
                CblasNoTrans,
                na,
                (int)d,
                -2.0,
                A,
                (int)d,
                0.0,
                dot,
                PAIR_TILE
            );

            /*
             * Pairs inside the diagonal tile.
             */
            for (int i = 0; i < na; i++) {
                for (int j = i + 1; j < na; j++) {
                    if (pair_update(
                            A + (size_t)i * (size_t)d,
                            first_a + a0 + i,
                            &knn_a[a0 + i],
                            norm_a[i],
                            A + (size_t)j * (size_t)d,
                            first_a + a0 + j,
                            &knn_a[a0 + j],
                            norm_a[j],
                            dot[(size_t)i * PAIR_TILE + j],
                            d
                        ) != 0) {
                        return -1;
                    }
                }
            }

            /*
             * Off-diagonal tiles are calculated once with DGEMM.
             */
            for (int64_t b0 = a0 + na;
                 b0 < count_a;
                 b0 += PAIR_TILE) {

                int nb = (int)(
                    count_a - b0 < PAIR_TILE ?
                    count_a - b0 : PAIR_TILE
                );

                const double *B =
                    block_a + (size_t)b0 * (size_t)d;

                if (pair_calculate_norms(
                        B, nb, d, norm_b) != 0) {
                    return -1;
                }

                cblas_dgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    na,
                    nb,
                    (int)d,
                    -2.0,
                    A,
                    (int)d,
                    B,
                    (int)d,
                    0.0,
                    dot,
                    PAIR_TILE
                );

                for (int i = 0; i < na; i++) {
                    for (int j = 0; j < nb; j++) {
                        if (pair_update(
                                A + (size_t)i * (size_t)d,
                                first_a + a0 + i,
                                &knn_a[a0 + i],
                                norm_a[i],
                                B + (size_t)j * (size_t)d,
                                first_a + b0 + j,
                                &knn_a[b0 + j],
                                norm_b[j],
                                dot[(size_t)i * PAIR_TILE + j],
                                d
                            ) != 0) {
                            return -1;
                        }
                    }
                }
            }
        }

        return 0;
    }

    /*
     * Case 2: two different, disjoint blocks.
     */
    for (int64_t a0 = 0; a0 < count_a;
         a0 += PAIR_TILE) {

        int na = (int)(
            count_a - a0 < PAIR_TILE ?
            count_a - a0 : PAIR_TILE
        );

        const double *A =
            block_a + (size_t)a0 * (size_t)d;

        if (pair_calculate_norms(
                A, na, d, norm_a) != 0) {
            return -1;
        }

        for (int64_t b0 = 0; b0 < count_b;
             b0 += PAIR_TILE) {

            int nb = (int)(
                count_b - b0 < PAIR_TILE ?
                count_b - b0 : PAIR_TILE
            );

            const double *B =
                block_b + (size_t)b0 * (size_t)d;

            if (pair_calculate_norms(
                    B, nb, d, norm_b) != 0) {
                return -1;
            }

            cblas_dgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                na,
                nb,
                (int)d,
                -2.0,
                A,
                (int)d,
                B,
                (int)d,
                0.0,
                dot,
                PAIR_TILE
            );

            for (int i = 0; i < na; i++) {
                for (int j = 0; j < nb; j++) {
                    if (pair_update(
                            A + (size_t)i * (size_t)d,
                            first_a + a0 + i,
                            &knn_a[a0 + i],
                            norm_a[i],
                            B + (size_t)j * (size_t)d,
                            first_b + b0 + j,
                            &knn_b[b0 + j],
                            norm_b[j],
                            dot[(size_t)i * PAIR_TILE + j],
                            d
                        ) != 0) {
                        return -1;
                    }
                }
            }
        }
    }

    return 0;
}
