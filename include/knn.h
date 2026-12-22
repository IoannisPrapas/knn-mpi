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
 * Insert a candidate into a list initialized with knn_list_init().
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


/*
 * Update the kNN lists of a query block using a candidate block.
 * Uses tiled BLAS matrix multiplication.
 *
 * queries         : query_count points, row-major.
 * query_first     : global index of the first query.
 * candidates      : candidate_count points, row-major.
 * candidate_first : global index of the first candidate.
 * knn             : one initialized kNN list per query point.
 *
 * Returns 0 on success, -1 on invalid input or computation failure.
 */
int knn_update_block_blas(
    const double *queries,
    int64_t query_first,
    int64_t query_count,
    const double *candidates,
    int64_t candidate_first,
    int64_t candidate_count,
    int64_t d,
    knn_list_t *knn
);

/*
 * Symmetric block update for Part 2.
 *
 * Computes each pairwise distance once and updates the kNN
 * lists of both points.
 *
 * all_knn must contain n initialized lists, indexed globally.
 *
 * For an intra-block computation, pass the same block twice.
 * Only one triangular half of the distance matrix is computed.
 */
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
);

/*
 * Part 3: update two disjoint point blocks symmetrically.
 *
 * knn_a contains count_a lists for block_a.
 * knn_b contains count_b lists for block_b.
 *
 * Each distance is calculated once and updates both lists.
 *
 * For an intra-block operation, both blocks and both
 * kNN arrays must refer to the same block.
 */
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
);

#endif /* KNN_H */
