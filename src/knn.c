#include "knn.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>


/* Return 1 if candidate a must appear before candidate b. */
static int candidate_before(
    double dist_a,
    int64_t idx_a,
    double dist_b,
    int64_t idx_b
) {
    if (dist_a < dist_b) {
        return 1;
    }

    if (dist_a > dist_b) {
        return 0;
    }

    return idx_a < idx_b;
}


/* Check the internal consistency of a kNN list. */
static int knn_list_valid(const knn_list_t *list) {
    if (list == NULL) {
        return 0;
    }

    int found_unused = 0;

    for (int i = 0; i < KNN_K; i++) {
        if (list->idx[i] == -1) {
            if (!isinf(list->dist2[i]) || list->dist2[i] < 0.0) {
                return 0;
            }

            found_unused = 1;
            continue;
        }

        if (found_unused ||
            list->idx[i] < 0 ||
            !isfinite(list->dist2[i]) ||
            list->dist2[i] < 0.0) {
            return 0;
        }

        if (i > 0 &&
            candidate_before(
                list->dist2[i],
                list->idx[i],
                list->dist2[i - 1],
                list->idx[i - 1]
            )) {
            return 0;
        }

        for (int j = 0; j < i; j++) {
            if (list->idx[j] == list->idx[i]) {
                return 0;
            }
        }
    }

    return 1;
}


/*
 * Insert into a list that is already known to be valid.
 * Returns 1 if changed, 0 otherwise.
 */
static int knn_list_insert_validated(
    knn_list_t *list,
    int64_t candidate_idx,
    double candidate_dist2
) {
    /* Handle a candidate that is already in the list. */
    for (int i = 0; i < KNN_K; i++) {
        if (list->idx[i] == candidate_idx) {
            if (candidate_dist2 >= list->dist2[i]) {
                return 0;
            }

            /* Remove the old occurrence. */
            for (int j = i; j < KNN_K - 1; j++) {
                list->idx[j] = list->idx[j + 1];
                list->dist2[j] = list->dist2[j + 1];
            }

            list->idx[KNN_K - 1] = -1;
            list->dist2[KNN_K - 1] = INFINITY;
            break;
        }
    }

    /* Find the insertion position. */
    int pos = KNN_K;

    for (int i = 0; i < KNN_K; i++) {
        if (list->idx[i] == -1 ||
            candidate_before(
                candidate_dist2,
                candidate_idx,
                list->dist2[i],
                list->idx[i]
            )) {
            pos = i;
            break;
        }
    }

    /* The candidate is not among the K best. */
    if (pos == KNN_K) {
        return 0;
    }

    /* Shift entries to make room. */
    for (int i = KNN_K - 1; i > pos; i--) {
        list->idx[i] = list->idx[i - 1];
        list->dist2[i] = list->dist2[i - 1];
    }

    list->idx[pos] = candidate_idx;
    list->dist2[pos] = candidate_dist2;

    return 1;
}


void knn_list_init(knn_list_t *list) {
    if (list == NULL) {
        return;
    }

    for (int i = 0; i < KNN_K; i++) {
        list->idx[i] = -1;
        list->dist2[i] = INFINITY;
    }
}


int knn_list_insert(
    knn_list_t *list,
    int64_t candidate_idx,
    double candidate_dist2
) {
    if (!knn_list_valid(list) ||
        candidate_idx < 0 ||
        !isfinite(candidate_dist2) ||
        candidate_dist2 < 0.0) {
        return -1;
    }

    return knn_list_insert_validated(
        list,
        candidate_idx,
        candidate_dist2
    );
}


int knn_list_merge(
    knn_list_t *dst,
    const knn_list_t *src
) {
    if (!knn_list_valid(dst) || !knn_list_valid(src)) {
        return -1;
    }

    /* Make merging safe when dst and src are the same list. */
    knn_list_t source_copy = *src;

    for (int i = 0; i < KNN_K; i++) {
        if (source_copy.idx[i] == -1) {
            break;
        }

        knn_list_insert_validated(
            dst,
            source_copy.idx[i],
            source_copy.dist2[i]
        );
    }

    return 0;
}


int knn_list_is_full(const knn_list_t *list) {
    if (!knn_list_valid(list)) {
        return 0;
    }

    for (int i = 0; i < KNN_K; i++) {
        if (list->idx[i] == -1) {
            return 0;
        }
    }

    return 1;
}


double knn_distance_squared(
    const double *a,
    const double *b,
    int64_t d
) {
    if (a == NULL || b == NULL || d <= 0) {
        return NAN;
    }

    double sum = 0.0;

    for (int64_t i = 0; i < d; i++) {
        double diff = a[i] - b[i];
        sum += diff * diff;

        if (!isfinite(sum)) {
            return NAN;
        }
    }

    return sum;
}


int knn_serial(
    const double *X,
    int64_t n,
    int64_t d,
    knn_list_t *knn
) {
    if (X == NULL || knn == NULL || n <= 0 || d <= 0) {
        return -1;
    }

    /* Check for integer overflow in n*d. */
    if (n > INT64_MAX / d) {
        return -1;
    }

    int64_t element_count = n * d;

    /* Check whether the required array sizes are representable. */
    if ((uint64_t)element_count > SIZE_MAX / sizeof(double) ||
        (uint64_t)n > SIZE_MAX / sizeof(knn_list_t)) {
        return -1;
    }

    /* Reject non-finite input coordinates. */
    for (int64_t i = 0; i < element_count; i++) {
        if (!isfinite(X[i])) {
            return -1;
        }
    }

    /* Initialize all result lists. */
    for (int64_t i = 0; i < n; i++) {
        knn_list_init(&knn[i]);
    }

    /*
     * Brute-force all ordered pairs.
     * Each point excludes itself.
     */
    for (int64_t i = 0; i < n; i++) {
        const double *xi = X + i * d;

        for (int64_t j = 0; j < n; j++) {
            if (i == j) {
                continue;
            }

            const double *xj = X + j * d;

            double dist2 = knn_distance_squared(xi, xj, d);

            if (!isfinite(dist2)) {
                return -1;
            }

            knn_list_insert_validated(&knn[i], j, dist2);
        }
    }

    return 0;
}
