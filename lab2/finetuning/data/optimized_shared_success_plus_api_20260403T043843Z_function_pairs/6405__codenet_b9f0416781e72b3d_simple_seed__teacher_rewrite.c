/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6405
 * Dataset record id: teacher::codenet_b9f0416781e72b3d_simple_seed::skeleton_first_v1
 * sample_id: codenet_b9f0416781e72b3d_simple_seed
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
int simple_seed_column_score(const int *A, const int *flip, int R, int C) {
    int ans = 0;
    for (int x = 0; x < C; ++x) {
        int res = 0;
        for (int y = 0; y < R; ++y) {
            res += (A[y * C + x] ^ (flip[y] & 1)) & 1;
        }
        ans += (res > (R - res)) ? res : (R - res);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_column_score(const int *A, const int *flip, int R, int C)
{
    if (R <= 0 || C <= 0) return 0;

    int32_t *colsum = (int32_t *)__builtin_alloca((size_t)C * sizeof(int32_t));

    size_t x0 = 0;
    while (x0 < (size_t)C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)C - x0);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(colsum + x0, z, vl);
        x0 += vl;
    }

    for (int y = 0; y < R; ++y) {
        int32_t t = (int32_t)(flip[y] & 1);
        const int32_t *row = (const int32_t *)(A + (size_t)y * (size_t)C);

        size_t x = 0;
        while (x < (size_t)C) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)C - x);

            vint32m1_t a = __riscv_vle32_v_i32m1(row + x, vl);
            a = __riscv_vxor_vx_i32m1(a, t, vl);
            a = __riscv_vand_vx_i32m1(a, 1, vl);

            vint32m1_t s = __riscv_vle32_v_i32m1(colsum + x, vl);
            s = __riscv_vadd_vv_i32m1(s, a, vl);
            __riscv_vse32_v_i32m1(colsum + x, s, vl);

            x += vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int x = 0; x < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - x));

        vint32m1_t vres = __riscv_vle32_v_i32m1(colsum + x, vl);
        vint32m1_t vR = __riscv_vmv_v_x_i32m1((int32_t)R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vres, vl);
        vbool32_t mtake = __riscv_vmsgt_vv_i32m1_b32(vres, vother, vl);
        vint32m1_t vbest = __riscv_vmerge_vvm_i32m1(vother, vres, mtake, vl);

        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vbest, vl);

        x += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ans = 0;
    __riscv_vse32_v_i32m1(&ans, vred, (size_t)1);
    return (int)ans;
}
