#include "knn.h"

#include <cblas.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <stddef.h>

#define SYMMETRIC_TILE 64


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


static int calculate_norms(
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


/* Update both endpoints of one pair using one distance calculation. */
static int update_pair(
    const double *point_a,
    int64_t index_a,
    double norm_a,
    const double *point_b,
    int64_t index_b,
    double norm_b,
    double dot_product,
    int64_t d,
    knn_list_t *all_knn
) {
    if (index_a == index_b) {
        return 0;
    }

    double dist2 = norm_a + norm_b + dot_product;
    double scale = norm_a + norm_b;

    if (!isfinite(dist2) || !isfinite(scale)) {
        return -1;
    }

    /*
     * Recalculate distances that are vulnerable to cancellation.
     */
    if (dist2 < 0.0 ||
        dist2 <= 64.0 * DBL_EPSILON * scale) {

        dist2 = direct_distance_squared(
            point_a, point_b, d
        );
    }

    if (!isfinite(dist2) || dist2 < 0.0) {
        return -1;
    }

    /*
     * The same distance is inserted into both endpoint lists.
     */
    if (knn_list_insert(
            &all_knn[index_a],
            index_b,
            dist2
        ) < 0) {
        return -1;
    }

    if (knn_list_insert(
            &all_knn[index_b],
            index_a,
            dist2
        ) < 0) {
        return -1;
    }

    return 0;
}


int knn_update_symmetric_block_blas(
    const double *block_a,
    int64_t first_a,
    int64_t count_a,
    const double *block_b,
    int64_t first_b,
    int64_t count_b,
    int64_t n,
    int64_t d,
    knn_list_t *all_knn
) {
    if (block_a == NULL ||
        block_b == NULL ||
        all_knn == NULL ||
        n <= KNN_K ||
        d <= 0 ||
        d > INT_MAX ||
        first_a < 0 ||
        first_b < 0 ||
        count_a <= 0 ||
        count_b <= 0 ||
        count_a > n ||
        count_b > n) {
        return -1;
    }

    if (first_a > n - count_a ||
        first_b > n - count_b) {
        return -1;
    }

    /*
     * The two ranges must either be identical or disjoint.
     */
    int same_block =
        first_a == first_b && count_a == count_b;

    int64_t end_a = first_a + count_a;
    int64_t end_b = first_b + count_b;

    if (!same_block &&
        first_a < end_b && first_b < end_a) {
        return -1;
    }

    double dot[SYMMETRIC_TILE * SYMMETRIC_TILE];
    double norm_a[SYMMETRIC_TILE];
    double norm_b[SYMMETRIC_TILE];

    /*
     * Case 1: the same block.
     *
     * DSYRK computes only the upper triangle of each diagonal
     * tile. Off-diagonal tiles use DGEMM once.
     */
    if (same_block) {
        for (int64_t a0 = 0; a0 < count_a;
             a0 += SYMMETRIC_TILE) {

            int na = (int)(
                count_a - a0 < SYMMETRIC_TILE ?
                count_a - a0 : SYMMETRIC_TILE
            );

            const double *A =
                block_a + (size_t)a0 * (size_t)d;

            if (calculate_norms(
                    A, na, d, norm_a) != 0) {
                return -1;
            }

            /* Diagonal tile: calculate the upper triangle only. */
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
                SYMMETRIC_TILE
            );

            for (int i = 0; i < na; i++) {
                for (int j = i + 1; j < na; j++) {
                    const double *point_i =
                        A + (size_t)i * (size_t)d;

                    const double *point_j =
                        A + (size_t)j * (size_t)d;

                    if (update_pair(
                            point_i,
                            first_a + a0 + i,
                            norm_a[i],
                            point_j,
                            first_a + a0 + j,
                            norm_a[j],
                            dot[(size_t)i * SYMMETRIC_TILE + j],
                            d,
                            all_knn
                        ) != 0) {
                        return -1;
                    }
                }
            }

            /*
             * Off-diagonal tiles: only tiles after the current
             * diagonal tile are processed.
             */
            for (int64_t b0 = a0 + na;
                 b0 < count_a;
                 b0 += SYMMETRIC_TILE) {

                int nb = (int)(
                    count_a - b0 < SYMMETRIC_TILE ?
                    count_a - b0 : SYMMETRIC_TILE
                );

                const double *B =
                    block_a + (size_t)b0 * (size_t)d;

                if (calculate_norms(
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
                    SYMMETRIC_TILE
                );

                for (int i = 0; i < na; i++) {
                    for (int j = 0; j < nb; j++) {
                        const double *point_i =
                            A + (size_t)i * (size_t)d;

                        const double *point_j =
                            B + (size_t)j * (size_t)d;

                        if (update_pair(
                                point_i,
                                first_a + a0 + i,
                                norm_a[i],
                                point_j,
                                first_a + b0 + j,
                                norm_b[j],
                                dot[(size_t)i * SYMMETRIC_TILE + j],
                                d,
                                all_knn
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
     *
     * Each cross-block pair is calculated once and updates
     * both global kNN lists.
     */
    for (int64_t a0 = 0; a0 < count_a;
         a0 += SYMMETRIC_TILE) {

        int na = (int)(
            count_a - a0 < SYMMETRIC_TILE ?
            count_a - a0 : SYMMETRIC_TILE
        );

        const double *A =
            block_a + (size_t)a0 * (size_t)d;

        if (calculate_norms(
                A, na, d, norm_a) != 0) {
            return -1;
        }

        for (int64_t b0 = 0; b0 < count_b;
             b0 += SYMMETRIC_TILE) {

            int nb = (int)(
                count_b - b0 < SYMMETRIC_TILE ?
                count_b - b0 : SYMMETRIC_TILE
            );

            const double *B =
                block_b + (size_t)b0 * (size_t)d;

            if (calculate_norms(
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
                SYMMETRIC_TILE
            );

            for (int i = 0; i < na; i++) {
                for (int j = 0; j < nb; j++) {
                    const double *point_i =
                        A + (size_t)i * (size_t)d;

                    const double *point_j =
                        B + (size_t)j * (size_t)d;

                    if (update_pair(
                            point_i,
                            first_a + a0 + i,
                            norm_a[i],
                            point_j,
                            first_b + b0 + j,
                            norm_b[j],
                            dot[(size_t)i * SYMMETRIC_TILE + j],
                            d,
                            all_knn
                        ) != 0) {
                        return -1;
                    }
                }
            }
        }
    }

    return 0;
}
