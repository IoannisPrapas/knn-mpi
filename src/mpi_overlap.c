#include "knn.h"
#include "knnio.h"

#include <mpi.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* Abort the MPI program when an unrecoverable error occurs. */
static void abort_job(int rank, const char *message) {
    fprintf(stderr, "[rank %d] ERROR: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}


/* First global index of the block belonging to process r. */
static int64_t block_first(int64_t n, int r, int p) {
    return n * r / p;
}


/* Number of points belonging to process r. */
static int64_t block_size(int64_t n, int r, int p) {
    return block_first(n, r + 1, p) - block_first(n, r, p);
}



static int parse_u64_decimal(const char *text, uint64_t *value) {
    if (text == NULL || *text == '\0') return -1;

    uint64_t result = 0;

    for (const char *p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return -1;

        uint64_t digit = (uint64_t)(*p - '0');

        if (result > (UINT64_MAX - digit) / 10) return -1;

        result = result * 10 + digit;
    }

    *value = result;
    return 0;
}

int main(int argc, char **argv) {
    int provided = 0;

    /*
     * Request MPI_THREAD_MULTIPLE because MVAPICH's asynchronous
     * progress thread is enabled for this assignment.
     */
    if (MPI_Init_thread(
            &argc,
            &argv,
            MPI_THREAD_MULTIPLE,
            &provided
        ) != MPI_SUCCESS) {
        return EXIT_FAILURE;
    }

    int rank, p;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (provided < MPI_THREAD_MULTIPLE) {
        abort_job(rank, "MPI_THREAD_MULTIPLE was not provided.");
    }

    const char *mode = getenv("KNN_BENCH_MODE");

    if (mode == NULL) {
        abort_job(rank, "Missing KNN_BENCH_MODE.");
    }

    int compute_only = strcmp(mode, "compute") == 0;
    int comm_only = strcmp(mode, "comm") == 0;
    int combined = strcmp(mode, "combined") == 0;

    if (!compute_only && !comm_only && !combined) {
        abort_job(rank, "Invalid benchmark mode.");
    }

    int personal_mode =
        (argc >= 2 && strcmp(argv[1], "personal") == 0);

    if ((personal_mode && argc != 3) ||
        (!personal_mode && argc != 4)) {
        if (rank == 0) {
            fprintf(stderr,
                    "Usage:\n"
                    "  %s <input.mat> <output.mat> <data-label>\n"
                    "  KNN_AEM=<AEM> %s personal <output.mat>\n",
                    argv[0], argv[0]);
        }

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const char *output_file = argv[2];
    const char *data_label = personal_mode ? "personal" : argv[3];

    /* ---------------------------------------------------------
     * 1. Read or generate this process's share of the dataset.
     * --------------------------------------------------------- */

    int64_t n = 0;
    int64_t d = 0;
    int64_t first = 0;
    int64_t m = 0;

    double *X = NULL;

    if (personal_mode) {
        uint64_t aem = 0;
        const char *aem_text = getenv("KNN_AEM");

        if (parse_u64_decimal(aem_text, &aem) != 0) {
            abort_job(rank,
                      "Set KNN_AEM to your numeric AEM in the job environment.");
        }

        n = INT64_C(1) << 19;
        d = 64;
        first = n * rank / p;
        m = n * (rank + 1) / p - first;

        X = personal_share(aem, n, d, first, m);

        if (X == NULL) {
            abort_job(rank, "Could not generate the personal dataset.");
        }
    } else {
        if (read_share(
                argv[1],
                rank,
                p,
                &n,
                &d,
                &first,
                &m,
                &X
            ) != 0) {
            abort_job(rank, "Could not read the dataset.");
        }
    }

    if (n <= KNN_K || d <= 0 || p > n || m <= 0) {
        abort_job(rank, "Invalid dataset dimensions or process count.");
    }

    if (first != block_first(n, rank, p) ||
        m != block_size(n, rank, p)) {
        abort_job(rank, "Unexpected data partition.");
    }

    /*
     * MPI point-to-point operations use int element counts.
     * We also use int counts and displacements for MPI_Gatherv.
     */
    if (d > INT_MAX ||
        n > INT_MAX / KNN_K) {
        abort_job(rank, "Dataset is too large for MPI int counts.");
    }

    int64_t max_m = n / p + (n % p != 0);

    if (max_m > INT_MAX / d ||
        (uint64_t)max_m >
            SIZE_MAX / sizeof(double) / (uint64_t)d) {
        abort_job(rank, "Point block is too large.");
    }

    if ((uint64_t)m > SIZE_MAX / sizeof(knn_list_t)) {
        abort_job(rank, "Local kNN allocation is too large.");
    }

    /*
     * All processes have finished reading before timing starts.
     */
    MPI_Barrier(MPI_COMM_WORLD);

    double total_start = MPI_Wtime();

    /* ---------------------------------------------------------
     * 2. Allocate local kNN lists and two communication buffers.
     * --------------------------------------------------------- */

    knn_list_t *knn = malloc((size_t)m * sizeof(*knn));

    size_t max_elements = (size_t)max_m * (size_t)d;

    double *buffer_a = malloc(max_elements * sizeof(double));
    double *buffer_b = malloc(max_elements * sizeof(double));

    if (knn == NULL || buffer_a == NULL || buffer_b == NULL) {
        abort_job(rank, "Memory allocation failed.");
    }

    for (int64_t i = 0; i < m; i++) {
        knn_list_init(&knn[i]);
    }

    /*
     * Copy the local block into the first communication buffer.
     * We can then release the original read_share allocation.
     */
    size_t local_elements = (size_t)m * (size_t)d;

    memcpy(
        buffer_a,
        X,
        local_elements * sizeof(double)
    );

    /*
     * Keep X unchanged: it contains this process's stable
     * query points throughout the entire ring computation.
     */

    double *current_buffer = buffer_a;
    double *next_buffer = buffer_b;

    int64_t current_first = first;
    int64_t current_m = m;

    int current_owner = rank;

    /* ---------------------------------------------------------
     * 3. Ring communication and local computation.
     * --------------------------------------------------------- */

    double compute_time = 0.0;
    double wait_time = 0.0;

    int next_rank = (rank + 1) % p;
    int previous_rank = (rank - 1 + p) % p;

    /*
     * Measure only the Ring, excluding initialization,
     * final gathering and MAT file output.
     */
    MPI_Barrier(MPI_COMM_WORLD);
    double ring_start = MPI_Wtime();

    for (int step = 0; step < p; step++) {
        MPI_Request requests[2];
	MPI_Status statuses[2];
        int request_count = 0;

        int next_owner = (current_owner - 1 + p) % p;

        int64_t next_first = block_first(n, next_owner, p);
        int64_t next_m = block_size(n, next_owner, p);

        /*
         * Start the next exchange before computation.
         *
         * The send buffer is not modified while MPI_Isend is active.
         * The receive buffer is separate from the current buffer.
         */
        if (step < p - 1) {
            int receive_count = (int)(next_m * d);
            int send_count = (int)(current_m * d);

            MPI_Irecv(
                next_buffer,
                receive_count,
                MPI_DOUBLE,
                previous_rank,
                100,
                MPI_COMM_WORLD,
                &requests[request_count++]
            );

            MPI_Isend(
                current_buffer,
                send_count,
                MPI_DOUBLE,
                next_rank,
                100,
                MPI_COMM_WORLD,
                &requests[request_count++]
            );
        }

        /*
         * Compute distances between:
         *   - this process's local query points;
         *   - the block currently held by this process.
         */
        /*
         * Compute mode: finish communication before BLAS.
         * Communication is excluded from compute_time.
         */
        if (compute_only && request_count > 0) {
            double wait_start = MPI_Wtime();

            MPI_Waitall(
                request_count,
                requests,
                statuses
            );

            wait_time += MPI_Wtime() - wait_start;
        }

        /*
         * Communication-only mode skips all distance calculations.
         */
        if (!comm_only) {
            double compute_start = MPI_Wtime();

            if (knn_update_block_blas(
                    X,
                    first,
                    m,
                    current_buffer,
                    current_first,
                    current_m,
                    d,
                    knn
                ) != 0) {
                abort_job(rank, "Benchmark BLAS computation failed.");
            }

            compute_time += MPI_Wtime() - compute_start;
        }

        /*
         * Combined and communication-only modes wait here.
         * Compute-only mode already completed the exchange.
         */
        if (step < p - 1) {
            if (!compute_only) {
                double wait_start = MPI_Wtime();

                MPI_Waitall(
                    request_count,
                    requests,
                    statuses
                );

                wait_time += MPI_Wtime() - wait_start;
            }

            /* Advance to the block received from the previous rank. */
            double *temporary = current_buffer;
            current_buffer = next_buffer;
            next_buffer = temporary;

            current_owner = next_owner;
            current_first = next_first;
            current_m = next_m;
        }
    }

    double ring_elapsed = MPI_Wtime() - ring_start;

    double local_benchmark =
        compute_only ? compute_time : ring_elapsed;

    double max_benchmark = 0.0;

    MPI_Reduce(
        &local_benchmark,
        &max_benchmark,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    if (rank == 0) {
        const char *job = getenv("SLURM_JOB_ID");
        const char *step_id = getenv("SLURM_STEP_ID");
        const char *progress = getenv("MPIR_CVAR_ASYNC_PROGRESS");

        int thread =
            progress != NULL && strcmp(progress, "1") == 0;

        printf("OVERLAP_CSV,%s,%s,%s,%d,%d,%.9f\n",
               job ? job : "0",
               step_id ? step_id : "0",
               mode,
               p,
               thread,
               max_benchmark);

        fflush(stdout);
    }

    /*
     * Communication-only mode produces no valid kNN lists.
     * Skip gathering and MAT output.
     */
    if (comm_only) {
        free(X);
        free(knn);
        free(buffer_a);
        free(buffer_b);

        MPI_Finalize();
        return EXIT_SUCCESS;
    }

    /* ---------------------------------------------------------
     * 4. Gather the local results.
     * --------------------------------------------------------- */

    int local_count = (int)(m * KNN_K);
    int total_count = (int)(n * KNN_K);

    int64_t *local_idx =
        malloc((size_t)local_count * sizeof(*local_idx));

    double *local_dist =
        malloc((size_t)local_count * sizeof(*local_dist));

    int *counts = malloc((size_t)p * sizeof(*counts));
    int *displacements = malloc((size_t)p * sizeof(*displacements));

    int64_t *global_idx = NULL;
    double *global_dist = NULL;

    if (local_idx == NULL ||
        local_dist == NULL ||
        counts == NULL ||
        displacements == NULL) {
        abort_job(rank, "Result allocation failed.");
    }

    for (int r = 0; r < p; r++) {
        int64_t r_first = block_first(n, r, p);
        int64_t r_m = block_size(n, r, p);

        counts[r] = (int)(r_m * KNN_K);
        displacements[r] = (int)(r_first * KNN_K);
    }

    if (rank == 0) {
        global_idx =
            malloc((size_t)total_count * sizeof(*global_idx));

        global_dist =
            malloc((size_t)total_count * sizeof(*global_dist));

        if (global_idx == NULL || global_dist == NULL) {
            abort_job(rank, "Global result allocation failed.");
        }
    }

    /*
     * Convert local kNN structures into contiguous arrays.
     * The distances are converted from squared distances.
     */
    for (int64_t i = 0; i < m; i++) {
        if (!knn_list_is_full(&knn[i])) {
            abort_job(rank, "A local kNN list is incomplete.");
        }

        for (int j = 0; j < KNN_K; j++) {
            size_t pos = (size_t)i * KNN_K + (size_t)j;

            local_idx[pos] = knn[i].idx[j];
            local_dist[pos] = sqrt(knn[i].dist2[j]);
        }
    }

    MPI_Gatherv(
        local_idx,
        local_count,
        MPI_INT64_T,
        global_idx,
        counts,
        displacements,
        MPI_INT64_T,
        0,
        MPI_COMM_WORLD
    );

    MPI_Gatherv(
        local_dist,
        local_count,
        MPI_DOUBLE,
        global_dist,
        counts,
        displacements,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    /* ---------------------------------------------------------
     * 5. Write the output on rank 0.
     * --------------------------------------------------------- */

    if (rank == 0) {
        if (write_knn(
                output_file,
                n,
                KNN_K,
                global_idx,
                global_dist
            ) != 0) {
            abort_job(rank, "Could not write the output MAT file.");
        }
    }

    /*
     * Ensure that every process has completed before measuring
     * the total elapsed time.
     */
    MPI_Barrier(MPI_COMM_WORLD);

    double local_total = MPI_Wtime() - total_start;

    double max_total = 0.0;
    double max_compute = 0.0;
    double max_wait = 0.0;

    MPI_Reduce(
        &local_total,
        &max_total,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    MPI_Reduce(
        &compute_time,
        &max_compute,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    MPI_Reduce(
        &wait_time,
        &max_wait,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    /* ---------------------------------------------------------
     * 6. Report timing information.
     * --------------------------------------------------------- */

    if (rank == 0) {
        const char *job = getenv("SLURM_JOB_ID");
        const char *step = getenv("SLURM_STEP_ID");
        const char *progress = getenv("MPIR_CVAR_ASYNC_PROGRESS");

        int thread_enabled =
            (progress != NULL && strcmp(progress, "1") == 0);

        printf("Dataset: n = %lld, d = %lld\n",
               (long long)n, (long long)d);

        printf("Processes: %d\n", p);

        printf("Results written to: %s\n", output_file);

        printf("BENCH_TOTAL_CSV,%s,%s,%s,1,%d,%d,%.6f\n",
               job ? job : "0",
               step ? step : "0",
               data_label,
               p,
               thread_enabled,
               max_total);

        printf("MAX_COMPUTE_SECONDS,%.6f\n", max_compute);
        printf("MAX_WAIT_SECONDS,%.6f\n", max_wait);
    }

    /* ---------------------------------------------------------
     * 7. Cleanup.
     * --------------------------------------------------------- */

    free(X);
    free(knn);
    free(buffer_a);
    free(buffer_b);

    free(local_idx);
    free(local_dist);

    free(counts);
    free(displacements);

    free(global_idx);
    free(global_dist);

    MPI_Finalize();

    return EXIT_SUCCESS;
}
