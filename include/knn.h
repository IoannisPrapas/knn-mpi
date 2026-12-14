#ifndef KNN_H
#define KNN_H

#include <stdint.h>
#include <stddef.h>

#define KNN_K 10

/*
 * One point's k nearest neighbors.
 *
 * idx[j]   : global index of neighbor j (0-based).
 * dist2[j] : squared Euclidean distance to neighbor j.
 *
 * Entries are sorted by:
 *   1. Increasing squared distance.
 *   2. Increasing global index (tie-breaking).
 *
 * An unused entry has:
 *   idx   = -1
 *   dist2 = INFINITY
 */
typedef struct {
    int64_t idx[KNN_K];
    double dist2[KNN_K];
} knn_list_t;


/* Initialize all entries of a kNN list. */
void knn_list_init(knn_list_t *list);


/*
 * Insert a candidate neighbor.
 *
 * Returns:
 *   1  if the list changed.
 *   0  if the candidate was not inserted.
 *  -1  if the arguments or candidate are invalid.
 */
int knn_list_insert(
    knn_list_t *list,
    int64_t candidate_idx,
    double candidate_dist2
);


/*
 * Merge two candidate lists.
 *
 * After the operation, dst contains the K best distinct
 * candidates from the union of the two lists.
 *
 * Safe when dst and src point to the same list.
 *
 * Returns 0 on success, -1 on invalid input.
 */
int knn_list_merge(
    knn_list_t *dst,
    const knn_list_t *src
);


/* Returns 1 if the list contains K valid entries, otherwise 0. */
int knn_list_is_full(const knn_list_t *list);


/*
 * Calculate squared Euclidean distance between two points.
 * Each point contains d consecutive doubles.
 * Returns NAN for invalid arguments.
 */
double knn_distance_squared(
    const double *a,
    const double *b,
    int64_t d
);


/*
 * Exact serial brute-force all-kNN reference implementation.
 *
 * X   : n points, row-major, n*d doubles.
 * n,d : number of points and dimensions.
 * knn : preallocated array of n knn_list_t structures.
 *
 * Excludes self-neighbors.
 *
 * Returns 0 on success, -1 on invalid input or failure.
 */
int knn_serial(
    const double *X,
    int64_t n,
    int64_t d,
    knn_list_t *knn
);

#endif /* KNN_H */
