/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3934
 * Dataset record id: teacher::codenet_9668c9ef1b6b2ef0_simple_seed::grounded_direct_v1
 * sample_id: codenet_9668c9ef1b6b2ef0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void solve_simple(int a, int b, const unsigned char *notgo, int *area) {
    int stride = b + 1;
    for (int i = 1; i <= a; ++i) {
        for (int j = 1; j <= b; ++j) {
            int idx = i * stride + j;
            if (i == 1 && j == 1) {
                area[idx] = 1;
                continue;
            }
            if (notgo[idx]) {
                area[idx] = 0;
                continue;
            }
            int left = (i > 1) ? area[(i - 1) * stride + j] : 0;
            int down = (j > 1) ? area[i * stride + (j - 1)] : 0;
            area[idx] = left + down;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve_simple(int a, int b, const unsigned char *notgo, int *area)
{
    int stride = b + 1;
    if (a <= 0 || b <= 0) {
        return;
    }

    int idx11 = 1 * stride + 1;
    area[idx11] = 1;

    for (int j = 2; j <= b; ++j) {
        int idx = 1 * stride + j;
        if (notgo[idx]) {
            area[idx] = 0;
        } else {
            area[idx] = area[idx - 1];
        }
    }

    for (int i = 2; i <= a; ++i) {
        int idx = i * stride + 1;
        if (notgo[idx]) {
            area[idx] = 0;
        } else {
            area[idx] = area[idx - stride];
        }
    }

    const int diag = stride - 1;
    const ptrdiff_t byte_step = (ptrdiff_t)diag * (ptrdiff_t)sizeof(int);

    for (int sum = 4; sum <= a + b; ++sum) {
        int i0 = sum - b;
        if (i0 < 2) i0 = 2;
        int i1 = sum - 2;
        if (i1 > a) i1 = a;
        if (i0 > i1) continue;

        for (int i = i0; i <= i1; ) {
            int remaining = i1 - i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            int j = sum - i;
            int idx = i * stride + j;

            const int32_t *above_base = (const int32_t *)(area + (idx - stride));
            const int32_t *left_base  = (const int32_t *)(area + (idx - 1));
            int32_t *out_base         = (int32_t *)(area + idx);

            vint32m1_t v_above = __riscv_vlse32_v_i32m1(above_base, byte_step, vl);
            vint32m1_t v_left  = __riscv_vlse32_v_i32m1(left_base,  byte_step, vl);
            vint32m1_t v_sum   = __riscv_vadd_vv_i32m1(v_above, v_left, vl);

            int32_t ng_buf[vl];
            for (size_t lane = 0; lane < vl; ++lane) {
                ng_buf[lane] = (int32_t)notgo[idx + (int)lane * diag];
            }
            vint32m1_t v_ng = __riscv_vle32_v_i32m1(ng_buf, vl);
            vbool32_t m_ng  = __riscv_vmsgt_vx_i32m1_b32(v_ng, 0, vl);

            vint32m1_t v_out = __riscv_vmerge_vxm_i32m1(v_sum, 0, m_ng, vl);
            __riscv_vsse32_v_i32m1(out_base, byte_step, v_out, vl);

            i += (int)vl;
        }
    }
}
