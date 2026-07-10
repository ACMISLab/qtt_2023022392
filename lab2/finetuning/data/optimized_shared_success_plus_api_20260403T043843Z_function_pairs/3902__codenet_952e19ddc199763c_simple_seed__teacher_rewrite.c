/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3902
 * Dataset record id: teacher::codenet_952e19ddc199763c_simple_seed::grounded_direct_v1
 * sample_id: codenet_952e19ddc199763c_simple_seed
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
int score_and_clear_runs(int *restrict row, const int *restrict starts, const int *restrict counts, int pair_count) {
    int ret = 0;
    for (int j = 0; j < pair_count; ++j) {
        int s = starts[j];
        int cnt = counts[j];
        int v = row[s];
        int active = (v != -1) && (cnt >= 3);
        ret += active ? (v * cnt) : 0;
        for (int k = 0; k < cnt; ++k) {
            row[s + k] = active ? -1 : row[s + k];
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_and_clear_runs(int *restrict row, const int *restrict starts, const int *restrict counts, int pair_count)
{
    int ret = 0;

    for (int j = 0; j < pair_count; ++j) {
        int s = starts[j];
        int cnt = counts[j];
        int v = row[s];
        int active = (v != -1) && (cnt >= 3);

        if (active) {
            ret += v * cnt;

            int k = 0;
            int32_t *dst = (int32_t *)(row + s);
            while (k < cnt) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - k));
                vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(dst + k, vneg1, vl);
                k += (int)vl;
            }
        }
    }

    return ret;
}
