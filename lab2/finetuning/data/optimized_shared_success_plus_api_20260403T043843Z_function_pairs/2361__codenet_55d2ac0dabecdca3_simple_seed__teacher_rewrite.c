/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2361
 * Dataset record id: teacher::codenet_55d2ac0dabecdca3_simple_seed::grounded_direct_v1
 * sample_id: codenet_55d2ac0dabecdca3_simple_seed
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
int score_and_clear_run(int *restrict row, int j, int cnt, int look, int res) {
    if (cnt >= 3) {
        res += look * cnt;
        for (int k = 0; k < cnt; ++k) {
            row[j + k] = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_and_clear_run(int *restrict row, int j, int cnt, int look, int res)
{
    if (cnt >= 3) {
        res += look * cnt;

        int32_t *base = (int32_t *)row + j;
        for (int k = 0; k < cnt; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - k));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(base + k, vz, vl);
            k += (int)vl;
        }
    }
    return res;
}
