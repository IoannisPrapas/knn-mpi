#ifndef KNN_MPI_REDUCE_H
#define KNN_MPI_REDUCE_H

#include "knn.h"
#include <mpi.h>

/*
 * Create:
 * 1. An MPI datatype representing knn_list_t.
 * 2. A commutative MPI operation that merges kNN lists.
 *
 * The caller must free the returned operation and datatype
 * with MPI_Op_free() and MPI_Type_free().
 */
int knn_mpi_reduction_create(
    MPI_Datatype *list_type,
    MPI_Op *merge_op
);

#endif
