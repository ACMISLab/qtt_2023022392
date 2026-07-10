/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2661
 * Dataset record id: teacher::codenet_61d3b5ff3291c15c_simple_seed::grounded_direct_v1
 * sample_id: codenet_61d3b5ff3291c15c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_dp_border(int N, int M, int dp[N + 1][M + 1])
{
    int flag = 0;
    for (int i = 1; i <= N; ++i)
    {
        flag |= (dp[i][1] == 0);
        dp[i][1] = flag ? 0 : 1;
    }
    flag = 0;
    for (int i = 1; i <= M; ++i)
    {
        flag |= (dp[1][i] == 0);
        dp[1][i] = flag ? 0 : 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dp_border(int N, int M, int dp[N + 1][M + 1])
{
    int flag = 0;
    ptrdiff_t col_stride = (ptrdiff_t)(M + 1) * (ptrdiff_t)sizeof(int);

    for (int i = 1; i <= N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
        int32_t *base = (int32_t *)&dp[i][1];

        if (flag) {
            __riscv_vsse32_v_i32m1(base, col_stride, __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)vl;
            continue;
        }

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, col_stride, vl);
        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        long first = __riscv_vfirst_m_b32(m0, vl);

        if (first < 0) {
            __riscv_vsse32_v_i32m1(base, col_stride, __riscv_vmv_v_x_i32m1(1, vl), vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mbefore =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)first, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t out = __riscv_vmerge_vvm_i32m1(zeros, ones, mbefore, vl);
            __riscv_vsse32_v_i32m1(base, col_stride, out, vl);
            flag = 1;
        }

        i += (int)vl;
    }

    flag = 0;
    for (int j = 1; j <= M; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - j + 1));
        int32_t *base = (int32_t *)&dp[1][j];

        if (flag) {
            __riscv_vse32_v_i32m1(base, __riscv_vmv_v_x_i32m1(0, vl), vl);
            j += (int)vl;
            continue;
        }

        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        long first = __riscv_vfirst_m_b32(m0, vl);

        if (first < 0) {
            __riscv_vse32_v_i32m1(base, __riscv_vmv_v_x_i32m1(1, vl), vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mbefore =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)first, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t out = __riscv_vmerge_vvm_i32m1(zeros, ones, mbefore, vl);
            __riscv_vse32_v_i32m1(base, out, vl);
            flag = 1;
        }

        j += (int)vl;
    }
}
