/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2820
 * Dataset record id: teacher::codenet_679c02df740cac1f_variant_b::grounded_direct_v1
 * sample_id: codenet_679c02df740cac1f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void block_gcd_blur(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r][c] = src[r][c];
            } else {
                int top = src[r - 1][c - 1] + src[r - 1][c] + src[r - 1][c + 1];
                int bottom = src[r + 1][c - 1] + src[r + 1][c] + src[r + 1][c + 1];
                int cross = src[r - 1][c] + src[r][c - 1] + src[r][c + 1] + src[r + 1][c];

                int a = top - cross;
                int b = bottom - cross;
                if (a < 0) a = -a;
                if (b < 0) b = -b;

                while (a != 0 && b != 0) {
                    if (a > b) {
                        a %= b;
                    } else {
                        b %= a;
                    }
                }

                dst[r][c] = a + b;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_gcd_blur(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&src[0][c], vl);
        __riscv_vse32_v_i32m1((int32_t *)&dst[0][c], v, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&src[rows - 1][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[rows - 1][c], v, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 1; r < rows - 1; ++r) {
            for (int cc = 0; cc < cols; ++cc) {
                dst[r][cc] = src[r][cc];
            }
        }
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        dst[r][0] = src[r][0];
        dst[r][cols - 1] = src[r][cols - 1];

        int cc = 1;
        while (cc < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - cc));

            vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][cc - 1], vl);
            vint32m1_t top_m = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][cc], vl);
            vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][cc + 1], vl);

            vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][cc - 1], vl);
            vint32m1_t bot_m = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][cc], vl);
            vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][cc + 1], vl);

            vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)&src[r][cc - 1], vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)&src[r][cc + 1], vl);

            vint32m1_t top = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_l, top_m, vl), top_r, vl);
            vint32m1_t bottom = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(bot_l, bot_m, vl), bot_r, vl);
            vint32m1_t cross = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_m, mid_l, vl),
                                                     __riscv_vadd_vv_i32m1(mid_r, bot_m, vl), vl);

            vint32m1_t va0 = __riscv_vsub_vv_i32m1(top, cross, vl);
            vint32m1_t vb0 = __riscv_vsub_vv_i32m1(bottom, cross, vl);

            vint32m1_t sign_a = __riscv_vsra_vx_i32m1(va0, 31, vl);
            vint32m1_t sign_b = __riscv_vsra_vx_i32m1(vb0, 31, vl);
            vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(va0, sign_a, vl), sign_a, vl);
            vint32m1_t vb = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vb0, sign_b, vl), sign_b, vl);

            vbool32_t ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            vbool32_t active = __riscv_vmand_mm_b32(ma, mb, vl);

            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vbool32_t a_gt_b = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);

                va = __riscv_vrem_vv_i32m1_m(do_a, va, vb, vl);
                vb = __riscv_vrem_vv_i32m1_m(do_b, vb, va, vl);

                ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
                mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                active = __riscv_vmand_mm_b32(ma, mb, vl);
            }

            vint32m1_t vg = __riscv_vadd_vv_i32m1(va, vb, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][cc], vg, vl);

            cc += (int)vl;
        }
    }
}
