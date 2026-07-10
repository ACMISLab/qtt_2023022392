/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6390
 * Dataset record id: teacher::codenet_a84cf63bc513aba7_simple_seed::skeleton_first_v1
 * sample_id: codenet_a84cf63bc513aba7_simple_seed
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
int drop_and_check_sum(int *grid, int h, int presum) {
    int sum = 0;
    for (int i = h * 5 - 1; i >= 0; --i) {
        int v = grid[i];
        v = (v > 0) ? (v - 1) : v;
        grid[i] = v;
        sum += v;
    }
    return sum != presum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int drop_and_check_sum(int *grid, int h, int presum)
{
    int n = h * 5;
    if (n <= 0) {
        return 0 != presum;
    }

    int32_t *p = (int32_t *)grid;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t idx = 0;
    size_t nn = (size_t)n;
    for (; idx + vlmax <= nn; idx += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vadj = __riscv_vmerge_vxm_i32m1(vzero, -1, mpos, vlmax);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(v, vadj, vlmax);

        __riscv_vse32_v_i32m1(p + idx, vnew, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vnew, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    int32_t tmp[1];

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vlmax);
    __riscv_vse32_v_i32m1(tmp, vred, vl1);

    int sum = (int)tmp[0];

    for (; idx < nn; ++idx) {
        int v = p[idx];
        v = (v > 0) ? (v - 1) : v;
        p[idx] = v;
        sum += v;
    }

    return sum != presum;
}
