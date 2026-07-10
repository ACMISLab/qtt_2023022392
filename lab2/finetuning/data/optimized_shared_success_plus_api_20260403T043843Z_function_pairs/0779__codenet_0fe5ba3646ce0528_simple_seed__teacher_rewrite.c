/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0779
 * Dataset record id: teacher::codenet_0fe5ba3646ce0528_simple_seed::grounded_direct_v1
 * sample_id: codenet_0fe5ba3646ce0528_simple_seed
 * split: train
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
void scatter_nonzero_and_clear_prefix(int h, int cnt, int *restrict row, const int *restrict next) {
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            row[next[i]] = row[i];
        }
    }
    for (int i = 0; i <= cnt; ++i) {
        row[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void scatter_nonzero_and_clear_prefix(int h, int cnt, int *restrict row, const int *restrict next)
{
    for (int i = h - 1; i >= 0; --i) {
        int v = row[i];
        if (v != 0) {
            row[next[i]] = v;
        }
    }

    if (cnt >= 0) {
        int32_t *row32 = (int32_t *)row;
        size_t remaining = (size_t)cnt + 1u;
        size_t i = 0;
        while (i < remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining - i);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(row32 + i, vz, vl);
            i += vl;
        }
    }
}
