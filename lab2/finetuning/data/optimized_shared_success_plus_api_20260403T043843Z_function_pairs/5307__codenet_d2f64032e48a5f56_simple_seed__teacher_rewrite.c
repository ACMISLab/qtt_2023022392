/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5307
 * Dataset record id: teacher::codenet_d2f64032e48a5f56_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2f64032e48a5f56_simple_seed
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
int update_ans_when_k_eq_R(const int *a, int R, int C, int k, int ans) {
    if (k == R) {
        int result = 0;
        for (int j = 0; j < C; ++j) {
            int upNum = 0;
            for (int i = 0; i < R; ++i) {
                if (a[i * C + j]) {
                    ++upNum;
                }
            }
            result += (upNum > (R - upNum)) ? upNum : (R - upNum);
        }
        if (result > ans) {
            ans = result;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans_when_k_eq_R(const int *a, int R, int C, int k, int ans)
{
    if (k == R) {
        int result = 0;

        for (int j = 0; j < C; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            for (int i = 0; i < R; ++i) {
                const int32_t *p = (const int32_t *)(a + (i * C + j));
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);
            }

            vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
            vint32m1_t vtwoup = __riscv_vadd_vv_i32m1(vcnt, vcnt, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vR, vtwoup, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vR, vabs, vl);
            vint32m1_t vbest = __riscv_vsra_vx_i32m1(vsum, 1, vl);

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vbest, vzero, vl);
            int32_t chunk_sum = 0;
            size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
            __riscv_vse32_v_i32m1(&chunk_sum, vred, vl1);
            result += (int)chunk_sum;

            j += (int)vl;
        }

        if (result > ans) {
            ans = result;
        }
    }

    return ans;
}
