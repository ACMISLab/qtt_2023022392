/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7196
 * Dataset record id: teacher::codenet_d78e06e97899f4a5_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d78e06e97899f4a5_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int *compact_positive_columns_5(int H, const int *restrict field, int *restrict new_field) {
    for (int idx = 0; idx < H * 5; ++idx) {
        new_field[idx] = 0;
    }
    for (int j = 0; j < 5; ++j) {
        int pos = H - 1;
        for (int i = H - 1; i >= 0; --i) {
            int v = field[i * 5 + j];
            int keep = (v > 0);
            int dst = pos * 5 + j;
            new_field[dst] = keep ? v : new_field[dst];
            pos -= keep;
        }
    }
    return new_field;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int* compact_positive_columns_5(int H, const int *restrict field, int *restrict new_field)
{
    int total = H * 5;
    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(new_field + idx), vz, vl);
        idx += (int)vl;
    }

    int pos0 = H - 1;
    int pos1 = H - 1;
    int pos2 = H - 1;
    int pos3 = H - 1;
    int pos4 = H - 1;

    for (int i = H - 1; i >= 0; --i) {
        const int *rowp = field + i * 5;

        int v0 = rowp[0];
        if (v0 > 0) {
            new_field[pos0 * 5 + 0] = v0;
            pos0 -= 1;
        }

        int v1 = rowp[1];
        if (v1 > 0) {
            new_field[pos1 * 5 + 1] = v1;
            pos1 -= 1;
        }

        int v2 = rowp[2];
        if (v2 > 0) {
            new_field[pos2 * 5 + 2] = v2;
            pos2 -= 1;
        }

        int v3 = rowp[3];
        if (v3 > 0) {
            new_field[pos3 * 5 + 3] = v3;
            pos3 -= 1;
        }

        int v4 = rowp[4];
        if (v4 > 0) {
            new_field[pos4 * 5 + 4] = v4;
            pos4 -= 1;
        }
    }

    return new_field;
}
