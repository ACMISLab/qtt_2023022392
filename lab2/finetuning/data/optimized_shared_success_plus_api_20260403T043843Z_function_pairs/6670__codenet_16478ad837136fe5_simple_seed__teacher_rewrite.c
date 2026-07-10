/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6670
 * Dataset record id: teacher::codenet_16478ad837136fe5_simple_seed::grounded_direct_v1
 * sample_id: codenet_16478ad837136fe5_simple_seed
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
int compact_nonzero_row(int h, int cnt, int *restrict next, int *restrict row) {
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            next[i] = cnt;
            --cnt;
        }
    }
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            row[next[i]] = row[i];
        }
    }
    for (int i = 0; i <= cnt; ++i) {
        row[i] = 0;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_nonzero_row(int h, int cnt, int *restrict next, int *restrict row)
{
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            next[i] = cnt;
            --cnt;
        }
    }

    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            row[next[i]] = row[i];
        }
    }

    if (cnt >= 0) {
        int n = cnt + 1;
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + i), vz, vl);
            i += (int)vl;
        }
    }

    return cnt;
}
