#include "knn_mpi_reduce.h"

#include <stddef.h>
#include <stdlib.h>


/*
 * MPI reduction callback.
 *
 * inout[i] becomes the merge of in[i] and inout[i].
 *
 * The operation is commutative and associative because
 * knn_list_merge keeps the K best distinct candidates,
 * using minimum distance for duplicate global indices.
 */
static void knn_list_merge_callback(
    void *invec,
    void *inoutvec,
    int *len,
    MPI_Datatype *datatype
) {
    (void)datatype;

    const knn_list_t *input = (const knn_list_t *)invec;
    knn_list_t *inout = (knn_list_t *)inoutvec;

    for (int i = 0; i < *len; i++) {
        /*
         * All lists must be valid before entering the collective.
         * MPI reduction callbacks have no error-return mechanism.
         */
        if (knn_list_merge(&inout[i], &input[i]) != 0) {
            abort();
        }
    }
}


int knn_mpi_reduction_create(
    MPI_Datatype *list_type,
    MPI_Op *merge_op
) {
    if (list_type == NULL || merge_op == NULL) {
        return MPI_ERR_ARG;
    }

    *list_type = MPI_DATATYPE_NULL;
    *merge_op = MPI_OP_NULL;

    int block_lengths[2] = {
        KNN_K,
        KNN_K
    };

    MPI_Aint displacements[2] = {
        (MPI_Aint)offsetof(knn_list_t, idx),
        (MPI_Aint)offsetof(knn_list_t, dist2)
    };

    MPI_Datatype member_types[2] = {
        MPI_INT64_T,
        MPI_DOUBLE
    };

    MPI_Datatype struct_type = MPI_DATATYPE_NULL;

    int rc = MPI_Type_create_struct(
        2,
        block_lengths,
        displacements,
        member_types,
        &struct_type
    );

    if (rc != MPI_SUCCESS) {
        return rc;
    }

    /*
     * Set the extent to sizeof(knn_list_t), including any
     * padding, so arrays of structures are handled correctly.
     */
    rc = MPI_Type_create_resized(
        struct_type,
        0,
        (MPI_Aint)sizeof(knn_list_t),
        list_type
    );

    MPI_Type_free(&struct_type);

    if (rc != MPI_SUCCESS) {
        return rc;
    }

    rc = MPI_Type_commit(list_type);

    if (rc != MPI_SUCCESS) {
        MPI_Type_free(list_type);
        return rc;
    }

    rc = MPI_Op_create(
        knn_list_merge_callback,
        1,
        merge_op
    );

    if (rc != MPI_SUCCESS) {
        MPI_Type_free(list_type);
        return rc;
    }

    return MPI_SUCCESS;
}
