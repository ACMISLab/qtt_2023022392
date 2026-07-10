/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6393
 * Dataset record id: teacher::codenet_a88b894be8698d46_simple_seed::skeleton_first_v1
 * sample_id: codenet_a88b894be8698d46_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum_done_and_clear(int H, int W, int *restrict table, const int *restrict done) {
    int ans = 0;
    int n = H * W;
    for (int idx = 0; idx < n; ++idx) {
        int v = table[idx];
        int m = done[idx] != 0;
        ans += m ? v : 0;
        table[idx] = m ? 0 : v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_done_and_clear(int H, int W, int *restrict table, const int *restrict done) {
    int n = H * W;
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t idx = 0;
    for (; idx + vlmax <= (size_t)n; idx += vlmax) {
        vint32m1_t vdone = __riscv_vle32_v_i32m1((const int32_t *)(done + idx), vlmax);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vdone, 0, vlmax);

        vint32m1_t vtab = __riscv_vle32_v_i32m1((const int32_t *)(table + idx), vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vtab, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vtab, 0, m, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(table + idx), vout, vlmax);
    }

    if (idx < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx);
        vint32m1_t vdone = __riscv_vle32_v_i32m1((const int32_t *)(done + idx), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vdone, 0, vl);

        vint32m1_t vtab = __riscv_vle32_v_i32m1((const int32_t *)(table + idx), vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vtab, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vtab, 0, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(table + idx), vout, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ans = 0;
    __riscv_vse32_v_i32m1(&ans, vsum, 1);
    return (int)ans;
}
