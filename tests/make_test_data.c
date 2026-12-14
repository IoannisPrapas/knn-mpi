#include <matio.h>
#include <stdio.h>

#define N 12
#define D 2

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <output.mat>\n", argv[0]);
        return 1;
    }

    const double points[N][D] = {
        { 0.0,  0.0},
        { 1.0,  0.0},
        { 0.0,  1.0},
        { 1.0,  1.0},
        { 2.0,  0.0},
        { 0.0,  2.0},
        { 2.0,  2.0},
        {-1.0,  0.0},
        { 0.0, -1.0},
        {-1.0, -1.0},
        { 3.0,  0.0},
        { 0.0,  3.0}
    };

    double X[N * D];

    /* Store each point in consecutive memory positions. */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < D; j++) {
            X[i * D + j] = points[i][j];
        }
    }

    /* MATLAB matrix dimensions: D x N. */
    size_t dims[2] = {D, N};

    mat_t *file = Mat_CreateVer(argv[1], NULL, MAT_FT_MAT73);

    if (file == NULL) {
        fprintf(stderr, "Cannot create %s\n", argv[1]);
        return 1;
    }

    matvar_t *var = Mat_VarCreate(
        "X",
        MAT_C_DOUBLE,
        MAT_T_DOUBLE,
        2,
        dims,
        X,
        0
    );

    if (var == NULL) {
        fprintf(stderr, "Cannot create MAT variable X.\n");
        Mat_Close(file);
        return 1;
    }

    int err = Mat_VarWrite(file, var, MAT_COMPRESSION_NONE);

    Mat_VarFree(var);
    Mat_Close(file);

    if (err != 0) {
        fprintf(stderr, "Cannot write test dataset.\n");
        return 1;
    }

    printf("Created test dataset: N=%d, D=%d\n", N, D);

    return 0;
}
