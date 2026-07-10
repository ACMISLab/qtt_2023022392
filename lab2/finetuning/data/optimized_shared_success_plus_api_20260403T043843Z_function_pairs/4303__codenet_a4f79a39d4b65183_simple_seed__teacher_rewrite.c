/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4303
 * Dataset record id: teacher::codenet_a4f79a39d4b65183_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4f79a39d4b65183_simple_seed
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
int update_ans_if_complete(int k, int R, int C, const int *b, int ans)
{
    if (k == R) {
        int tmp = 0;
        for (int i = 0; i < C; i++) {
            int num = 0;
            for (int j = 0; j < R; j++) {
                if (b[j * C + i]) {
                    num++;
                }
            }
            tmp += (num > (R - num)) ? num : (R - num);
        }
        ans = (ans > tmp) ? ans : tmp;
        return ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans_if_complete(int k, int R, int C, const int *b, int ans)
{
    if (k != R) return ans;

    if (C <= 0) {
        return (ans > 0) ? ans : 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *rowp = (const int32_t *)(b + (size_t)j * (size_t)C + (size_t)i);
            vint32m1_t x = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vcnt, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vbest, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);

    return (ans > (int)tmp) ? ans : (int)tmp;
}
