#include "knn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define TEST_N 12
#define TEST_D 2

typedef struct {
    int64_t idx;
    double dist2;
} candidate_t;


/* Independent sorting rule for the reference results. */
static int compare_candidates(const void *a, const void *b) {
    const candidate_t *ca = (const candidate_t *)a;
    const candidate_t *cb = (const candidate_t *)b;

    if (ca->dist2 < cb->dist2) return -1;
    if (ca->dist2 > cb->dist2) return 1;

    if (ca->idx < cb->idx) return -1;
    if (ca->idx > cb->idx) return 1;

    return 0;
}


static int test_list_operations(void) {
    knn_list_t a;
    knn_list_t b;

    knn_list_init(&a);
    knn_list_init(&b);

    if (knn_list_insert(&a, 5, 1.0) != 1) return -1;
    if (knn_list_insert(&a, 2, 1.0) != 1) return -1;
    if (knn_list_insert(&a, 7, 0.5) != 1) return -1;

    /* Equal distances must be ordered by global index. */
    if (a.idx[0] != 7 || a.idx[1] != 2 || a.idx[2] != 5) {
        return -1;
    }

    /* A better distance for an existing index must update it. */
    if (knn_list_insert(&a, 5, 0.25) != 1) return -1;

    if (a.idx[0] != 5 || a.dist2[0] != 0.25) {
        return -1;
    }

    /* A worse duplicate must not change the list. */
    if (knn_list_insert(&a, 5, 0.30) != 0) return -1;

    if (knn_list_insert(&b, 9, 0.1) != 1) return -1;

    /* Merge must succeed and preserve sorted order. */
    if (knn_list_merge(&a, &b) != 0) return -1;

    if (a.idx[0] != 9 || a.idx[1] != 5) {
        return -1;
    }

    /* Self-merge must also be safe. */
    if (knn_list_merge(&a, &a) != 0) return -1;

    if (knn_list_is_full(&a) != 0) return -1;

    /* Invalid candidates must be rejected. */
    if (knn_list_insert(&a, -1, 1.0) != -1) return -1;
    if (knn_list_insert(&a, 10, -1.0) != -1) return -1;
    if (knn_list_insert(&a, 10, NAN) != -1) return -1;

    return 0;
}



/* Compare two complete kNN list representations. */
static int same_knn_list(
    const knn_list_t *a,
    const knn_list_t *b
) {
    for (int i = 0; i < KNN_K; i++) {
        if (a->idx[i] != b->idx[i] ||
            a->dist2[i] != b->dist2[i]) {
            return 0;
        }
    }

    return 1;
}


/* Populate a list with overlapping candidate indices. */
static int fill_merge_list(
    knn_list_t *list,
    int first,
    int last,
    double offset
) {
    knn_list_init(list);

    for (int idx = first; idx < last; idx++) {
        double distance =
            1.0 + (double)((idx * 17 + 3) % 37) + offset;

        if (knn_list_insert(list, idx, distance) < 0) {
            return -1;
        }
    }

    return 0;
}


/* Test commutativity and associativity of kNN list merging. */
static int test_merge_algebra(void) {
    knn_list_t A, B, C;
    knn_list_t AB, BA;
    knn_list_t left, BC, right;

    /*
     * The lists overlap in candidate indices.
     * The same index may have slightly different distances.
     */
    if (fill_merge_list(&A, 0, 20, 0.30) != 0 ||
        fill_merge_list(&B, 7, 27, 0.20) != 0 ||
        fill_merge_list(&C, 14, 34, 0.10) != 0) {
        return -1;
    }

    /* Commutativity: merge(A,B) == merge(B,A). */
    AB = A;
    BA = B;

    if (knn_list_merge(&AB, &B) != 0 ||
        knn_list_merge(&BA, &A) != 0) {
        return -1;
    }

    if (!same_knn_list(&AB, &BA)) {
        fprintf(stderr, "Merge is not commutative.\n");
        return -1;
    }

    /* Left side: merge(merge(A,B),C). */
    left = AB;

    if (knn_list_merge(&left, &C) != 0) {
        return -1;
    }

    /* Right side: merge(A,merge(B,C)). */
    BC = B;

    if (knn_list_merge(&BC, &C) != 0) {
        return -1;
    }

    right = A;

    if (knn_list_merge(&right, &BC) != 0) {
        return -1;
    }

    if (!same_knn_list(&left, &right)) {
        fprintf(stderr, "Merge is not associative.\n");
        return -1;
    }

    printf("PASS: Merge commutativity\n");
    printf("PASS: Merge associativity\n");

    return 0;
}


static int test_distance(void) {
    const double a[2] = {0.0, 0.0};
    const double b[2] = {3.0, 4.0};

    double dist2 = knn_distance_squared(a, b, 2);

    if (fabs(dist2 - 25.0) > 1e-12) {
        return -1;
    }

    if (!isnan(knn_distance_squared(NULL, b, 2))) {
        return -1;
    }

    return 0;
}


static int test_serial(void) {
    const double X[TEST_N * TEST_D] = {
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

    knn_list_t actual[TEST_N];

    if (knn_serial(X, TEST_N, TEST_D, actual) != 0) {
        fprintf(stderr, "knn_serial returned an error\n");
        return -1;
    }

    /*
     * Build an independent reference for every point:
     * calculate all distances, sort them, and compare
     * the first K results with knn_serial.
     */
    for (int64_t i = 0; i < TEST_N; i++) {
        candidate_t candidates[TEST_N - 1];
        int count = 0;

        for (int64_t j = 0; j < TEST_N; j++) {
            if (i == j) continue;

            double dx = X[i * TEST_D] - X[j * TEST_D];
            double dy = X[i * TEST_D + 1] - X[j * TEST_D + 1];

            candidates[count].idx = j;
            candidates[count].dist2 = dx * dx + dy * dy;
            count++;
        }

        qsort(
            candidates,
            (size_t)count,
            sizeof(candidate_t),
            compare_candidates
        );

        if (!knn_list_is_full(&actual[i])) {
            fprintf(stderr, "Point %lld has fewer than K neighbors\n",
                    (long long)i);
            return -1;
        }

        for (int k = 0; k < KNN_K; k++) {
            if (actual[i].idx[k] != candidates[k].idx ||
                fabs(actual[i].dist2[k] - candidates[k].dist2) > 1e-12) {

                fprintf(stderr,
                        "Mismatch: point %lld, neighbor %d\n",
                        (long long)i, k);

                return -1;
            }
        }
    }

    return 0;
}


int main(void) {
    if (test_list_operations() != 0) {
        fprintf(stderr, "FAIL: list operations\n");
        return EXIT_FAILURE;
    }

    if (test_merge_algebra() != 0) {
        fprintf(stderr, "FAIL: merge algebra\n");
        return EXIT_FAILURE;
    }

    if (test_distance() != 0) {
        fprintf(stderr, "FAIL: distance calculation\n");
        return EXIT_FAILURE;
    }

    if (test_serial() != 0) {
        fprintf(stderr, "FAIL: serial all-kNN\n");
        return EXIT_FAILURE;
    }

    printf("All kNN tests passed.\n");
    return EXIT_SUCCESS;
}
