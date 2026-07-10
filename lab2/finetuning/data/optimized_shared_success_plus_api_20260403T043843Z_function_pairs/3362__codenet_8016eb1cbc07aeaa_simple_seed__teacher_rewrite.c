/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3362
 * Dataset record id: teacher::codenet_8016eb1cbc07aeaa_simple_seed::grounded_direct_v1
 * sample_id: codenet_8016eb1cbc07aeaa_simple_seed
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
int calc(int n, int sum, const int *a, int R, int C) {
    for (int i = 0; i < C; i++) {
        int pr = 0;
        for (int j = 0; j < R; j++) {
            int v = a[j * C + i];
            if (n & (1u << j)) {
                pr += v ? -1 : 1;
            } else {
                pr += v ? 1 : -1;
            }
        }
        if (pr > 0) {
            sum += pr;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int n, int sum, const int *a, int R, int C)
{
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t pr_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vec_ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vec_minus_ones = __riscv_vmv_v_x_i32m1(-1, vl);

        for (int j = 0; j < R; j++) {
            const int32_t *p = (const int32_t *)(a + (size_t)j * (size_t)C + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            vint32m1_t delta;
            if (n & (1u << j)) {
                delta = __riscv_vmerge_vxm_i32m1(vec_ones, -1, nz, vl);
            } else {
                delta = __riscv_vmerge_vxm_i32m1(vec_minus_ones, 1, nz, vl);
            }
            pr_vec = __riscv_vadd_vv_i32m1(pr_vec, delta, vl);
        }

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(pr_vec, 0, vl);
        __riscv_vsetvl_e64m2(vl);
        vint64m2_t pr64 = __riscv_vwadd_vx_i64m2(pr_vec, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m2_m(mpos, vsum_acc, pr64, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero, vlmax);
    long long add = __riscv_vmv_x_s_i64m1_i64(vres);
    return sum + (int)add;
}
