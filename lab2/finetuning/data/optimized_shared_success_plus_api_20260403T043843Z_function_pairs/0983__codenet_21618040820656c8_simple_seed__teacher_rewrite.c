/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0983
 * Dataset record id: teacher::codenet_21618040820656c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_21618040820656c8_simple_seed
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
int restore_shuffled_top(const int input[][2], int R) {
    int whtop = 1;
    if (R <= 0) return input[0][0];

    while (R > 0 && input[R][1] != 0) {
        if (whtop <= input[R][1]) {
            whtop = whtop + input[R][0] - 1;
        } else if (input[R][0] + input[R][1] - 1 >= whtop) {
            whtop = whtop - input[R][1];
        }
        --R;
    }

    return input[0][0] - whtop + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int restore_shuffled_top(const int input[][2], int R)
{
    int whtop = 1;
    if (R <= 0) return input[0][0];

    int r = R;
    while (r > 0 && input[r][1] != 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)r);
        const int32_t *base_a = (const int32_t *)&input[r][0];
        const int32_t *base_b = (const int32_t *)&input[r][1];

        vint32m1_t va = __riscv_vlse32_v_i32m1(base_a, (ptrdiff_t)-8, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base_b, (ptrdiff_t)-8, vl);

        vbool32_t mb_nonzero = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
        vbool32_t mb_lt = __riscv_vmslt_vx_i32m1_b32(vb, whtop, vl);

        vint32m1_t vab = __riscv_vadd_vv_i32m1(va, vb, vl);
        vab = __riscv_vadd_vx_i32m1(vab, -1, vl);
        vbool32_t mab_lt = __riscv_vmslt_vx_i32m1_b32(vab, whtop, vl);

        vbool32_t mskip = __riscv_vmand_mm_b32(mb_nonzero, __riscv_vmand_mm_b32(mb_lt, mab_lt, vl), vl);
        size_t can_skip = __riscv_vcpop_m_b32(mskip, vl);
        if (can_skip == vl) {
            r -= (int)vl;
            continue;
        }

        break;
    }

    while (r > 0 && input[r][1] != 0) {
        int b = input[r][1];
        int a = input[r][0];
        if (whtop <= b) {
            whtop = whtop + a - 1;
        } else if (a + b - 1 >= whtop) {
            whtop = whtop - b;
        }
        --r;
    }

    return input[0][0] - whtop + 1;
}
