/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4445
 * Dataset record id: teacher::codenet_abca3b9cf27a42d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_abca3b9cf27a42d6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(int *arr, int n) {
    int score = 0;
    int i = 0;
    while (i < n) {
        int v = arr[i];
        int hit = v > 0;
        arr[i] = v - hit * v;
        score += hit;
        ++i;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t n_sz = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_sz);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vacc = vzero;
    size_t i = 0;
    while (i + vlmax <= n_sz) {
        const int32_t *base_in = (const int32_t *)(arr + i);
        int32_t *base_out = (int32_t *)(arr + i);

        const vint32m1_t v = __riscv_vle32_v_i32m1(base_in, vlmax);
        const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        const vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, mpos, vlmax);
        __riscv_vse32_v_i32m1(base_out, out, vlmax);

        const vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vhit, vlmax);
        i += vlmax;
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t score32 = 0;
    __riscv_vse32_v_i32m1(&score32, vred, 1);
    int score = (int)score32;

    for (; i < n_sz; ++i) {
        const int v = arr[i];
        if (v > 0) {
            arr[i] = 0;
            ++score;
        }
    }

    return score;
}
