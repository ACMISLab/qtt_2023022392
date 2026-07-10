/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0333
 * Dataset record id: teacher::codenet_032bcb38706b3c41_variant_b::grounded_direct_v1
 * sample_id: codenet_032bcb38706b3c41_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void compute_binary_distance_field(const unsigned char *grid, int rows, int cols, int *out) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int rowOnes[rows];
    int colOnes[cols];

    for (int r = 0; r < rows; ++r) {
        rowOnes[r] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        colOnes[c] = 0;
    }

    int totalOnes = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (grid[r * cols + c] != 0) {
                rowOnes[r] += 1;
                colOnes[c] += 1;
                totalOnes += 1;
            }
        }
    }

    long long rowDist[rows];
    long long colDist[cols];

    long long current = 0;
    for (int r = 0; r < rows; ++r) {
        current += (long long)r * rowOnes[r];
    }

    long long leftOnes = 0;
    long long rightOnes = totalOnes;
    for (int r = 0; r < rows; ++r) {
        rowDist[r] = current;
        leftOnes += rowOnes[r];
        rightOnes -= rowOnes[r];
        current += leftOnes - rightOnes;
    }

    current = 0;
    for (int c = 0; c < cols; ++c) {
        current += (long long)c * colOnes[c];
    }

    leftOnes = 0;
    rightOnes = totalOnes;
    for (int c = 0; c < cols; ++c) {
        colDist[c] = current;
        leftOnes += colOnes[c];
        rightOnes -= colOnes[c];
        current += leftOnes - rightOnes;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r * cols + c] = (int)(rowDist[r] + colDist[c]);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_binary_distance_field(const unsigned char *grid, int rows, int cols, int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int rowOnes[rows];
    int colOnes[cols];

    int r0 = 0;
    while (r0 < rows) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r0));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(rowOnes + r0), vz, vl);
        r0 += (int)vl;
    }

    int c0 = 0;
    while (c0 < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(colOnes + c0), vz, vl);
        c0 += (int)vl;
    }

    int totalOnes = 0;
    for (int r = 0; r < rows; ++r) {
        const unsigned char *rowPtr = grid + r * cols;
        int rowCount = 0;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint8mf4_t vb = __riscv_vle8_v_u8mf4((const uint8_t *)(rowPtr + c), vl);
            vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vb, 0, vl);

            rowCount += (int)__riscv_vcpop_m_b32(m, vl);

            vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(colOnes + c), vl);
            vint32m1_t vinc =
                __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
            vcol = __riscv_vadd_vv_i32m1(vcol, vinc, vl);
            __riscv_vse32_v_i32m1((int32_t *)(colOnes + c), vcol, vl);

            c += (int)vl;
        }

        rowOnes[r] = rowCount;
        totalOnes += rowCount;
    }

    long long rowDist[rows];
    long long colDist[cols];

    long long current = 0;
    for (int r = 0; r < rows; ++r) {
        current += (long long)r * (long long)rowOnes[r];
    }

    long long leftOnes = 0;
    long long rightOnes = (long long)totalOnes;
    for (int r = 0; r < rows; ++r) {
        rowDist[r] = current;
        leftOnes += (long long)rowOnes[r];
        rightOnes -= (long long)rowOnes[r];
        current += leftOnes - rightOnes;
    }

    current = 0;
    for (int c = 0; c < cols; ++c) {
        current += (long long)c * (long long)colOnes[c];
    }

    leftOnes = 0;
    rightOnes = (long long)totalOnes;
    for (int c = 0; c < cols; ++c) {
        colDist[c] = current;
        leftOnes += (long long)colOnes[c];
        rightOnes -= (long long)colOnes[c];
        current += leftOnes - rightOnes;
    }

    int colDist32[cols];
    for (int c = 0; c < cols; ++c) {
        colDist32[c] = (int)colDist[c];
    }

    for (int r = 0; r < rows; ++r) {
        int base = (int)rowDist[r];
        int rowOffset = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(colDist32 + c), vl);
            vint32m1_t vout = __riscv_vadd_vx_i32m1(vcol, (int32_t)base, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + rowOffset + c), vout, vl);
            c += (int)vl;
        }
    }
}
