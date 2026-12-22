#include "knn.h"
#include "knn_mpi_reduce.h"

#include <mpi.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>


/*
 * Generate a deterministic partial candidate list.
 * Different ranks may contribute the same candidate index
 * with different distances.
 */
static int make_partial(
    knn_list_t *list,
    int query,
    int contributor
) {
    knn_list_init(list);

    for (int slot = 0; slot < 15; slot++) {
        int logical_candidate =
            (contributor * 7 + slot) % 31;

        int64_t idx =
            (int64_t)query * 100000 +
            logical_candidate + 1;

        /* Same candidate must always have the same distance. */
        double dist =
            (double)(1 + (logical_candidate * 13 +
                          query * 3) % 97);

        if (knn_list_insert(list, idx, dist) < 0) {
            return -1;
        }
    }

    return 0;
}


/* Construct an independent expected result. */
static int make_expected(
    knn_list_t *expected,
    int query,
    int processes
) {
    knn_list_init(expected);

    for (int r = 0; r < processes; r++) {
        knn_list_t partial;

        if (make_partial(&partial, query, r) != 0) {
            return -1;
        }

        if (knn_list_merge(expected, &partial) != 0) {
            return -1;
        }
    }

    return 0;
}


static int compare_lists(
    const knn_list_t *actual,
    const knn_list_t *expected
) {
    for (int k = 0; k < KNN_K; k++) {
        if (actual->idx[k] != expected->idx[k]) {
            return -1;
        }

        if (fabs(actual->dist2[k] - expected->dist2[k]) >
            1e-12 * fmax(1.0, fabs(expected->dist2[k]))) {
            return -1;
        }
    }

    return 0;
}


int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, processes;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    if (processes < 2) {
        if (rank == 0) {
            fprintf(stderr, "Run this test with at least 2 processes.\n");
        }

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    MPI_Datatype list_type;
    MPI_Op merge_op;

    if (knn_mpi_reduction_create(&list_type, &merge_op) != MPI_SUCCESS) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    knn_list_t *sendbuf =
        calloc((size_t)processes, sizeof(*sendbuf));

    int *recvcounts = malloc((size_t)processes * sizeof(*recvcounts));

    if (sendbuf == NULL || recvcounts == NULL) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Each process contributes one list per global query. */
    for (int q = 0; q < processes; q++) {
        if (make_partial(&sendbuf[q], q, rank) != 0) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        recvcounts[q] = 1;
    }

    knn_list_t result;

    /*
     * Reduce all partial lists and scatter one final list
     * to each process.
     */
    int rc = MPI_Reduce_scatter(
        sendbuf,
        &result,
        recvcounts,
        list_type,
        merge_op,
        MPI_COMM_WORLD
    );

    if (rc != MPI_SUCCESS) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Independently calculate the expected list for this rank. */
    knn_list_t expected;

    if (make_expected(&expected, rank, processes) != 0 ||
        compare_lists(&result, &expected) != 0) {

        fprintf(stderr,
                "[rank %d] MPI reduction result mismatch.\n",
                rank);

        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (rank == 0) {
        printf("PASS: MPI custom kNN reduction with %d processes.\n",
               processes);
    }

    free(sendbuf);
    free(recvcounts);

    MPI_Op_free(&merge_op);
    MPI_Type_free(&list_type);

    MPI_Finalize();

    return EXIT_SUCCESS;
}
