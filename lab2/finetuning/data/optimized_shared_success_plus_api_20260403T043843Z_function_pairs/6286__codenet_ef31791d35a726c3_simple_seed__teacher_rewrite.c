/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6286
 * Dataset record id: teacher::codenet_ef31791d35a726c3_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ef31791d35a726c3_simple_seed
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
int simple_seed(const int *pan, int R, int C) {
    int sum = 0;
    for (int i = 0; i < C; ++i) {
        int num = 0;
        for (int j = 0; j < R; ++j) {
            if (pan[j * C + i] == 1) {
                ++num;
            }
        }
        int other = R - num;
        sum += (num > other) ? num : other;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stdint.h>

int simple_seed(const int *pan, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int sum = 0;

    for (int i0 = 0; i0 < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i0));

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        const int32_t *base = (const int32_t *)(pan + i0);

        for (int j = 0; j < R; ++j) {
            const int32_t *row = base + (size_t)j * (size_t)C;
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            vint32m1_t vcnt_inc = __riscv_vadd_vx_i32m1(vcnt, 1, vl);
            vcnt = __riscv_vmerge_vvm_i32m1(vcnt, vcnt_inc, m1, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vcnt, vl);
        vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vcnt, vother, vl);
        vint32m1_t vbest = __riscv_vmerge_vvm_i32m1(vother, vcnt, mgt, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vbest, vzero, vl);
        int32_t chunk_sum = __riscv_vmv_x_s_i32m1_i32(vred);
        sum += (int)chunk_sum;

        i0 += (int)vl;
    }

    return sum;
}
