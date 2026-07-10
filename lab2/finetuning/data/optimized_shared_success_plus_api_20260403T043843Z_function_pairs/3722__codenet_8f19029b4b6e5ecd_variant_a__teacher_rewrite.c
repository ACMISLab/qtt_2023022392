/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3722
 * Dataset record id: teacher::codenet_8f19029b4b6e5ecd_variant_a::grounded_direct_v1
 * sample_id: codenet_8f19029b4b6e5ecd_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_window_prefix(const int *input, unsigned char *flag, int *prefix, int n, int stride, int low, int high)
{
    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    int i = 0;
    while (i < n) {
        int v = input[i];
        flag[i] = (unsigned char)((v >= low && v <= high) ? 1 : 0);
        i++;
    }

    int lane = 0;
    int jump_limit = high - low;
    while (lane < stride && lane < n) {
        int idx = lane + stride;
        while (idx < n) {
            int prev = idx - stride;
            int diff = input[idx] - input[prev];
            if (diff < 0) {
                diff = -diff;
            }

            if (flag[prev] == 0 && input[idx] > high) {
                flag[idx] = 0;
            } else if (diff > jump_limit) {
                flag[idx] = 0;
            } else if (input[idx] >= low && input[idx] <= high) {
                flag[idx] = 1;
            }

            idx += stride;
        }
        lane++;
    }

    prefix[0] = (int)flag[0];
    i = 1;
    while (i < n) {
        prefix[i] = prefix[i - 1] + (int)flag[i];
        i++;
    }

    return prefix[n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_prefix(const int *input, unsigned char *flag, int *prefix, int n, int stride, int low,
                         int high)
{
    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(input + i), vl);
        vbool8_t m_ge = __riscv_vmsge_vx_i32m4_b8(v, low, vl);
        vbool8_t m_le = __riscv_vmsle_vx_i32m4_b8(v, high, vl);
        vbool8_t m_in = __riscv_vmand_mm_b8(m_ge, m_le, vl);

        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t v1 = __riscv_vmv_v_x_u8m1(1, vl);
        vuint8m1_t vf = __riscv_vmerge_vvm_u8m1(v0, v1, m_in, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(flag + i), vf, vl);

        i += (int)vl;
    }

    int jump_limit = high - low;
    if (stride < n) {
        i = stride;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
            vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(input + i), vl);
            vint32m4_t vprev = __riscv_vle32_v_i32m4((const int32_t *)(input + i - stride), vl);
            vint32m4_t vdiff = __riscv_vsub_vv_i32m4(vcur, vprev, vl);

            vbool8_t m_neg = __riscv_vmslt_vx_i32m4_b8(vdiff, 0, vl);
            vint32m4_t vneg = __riscv_vneg_v_i32m4(vdiff, vl);
            vdiff = __riscv_vmerge_vvm_i32m4(vdiff, vneg, m_neg, vl);

            vbool8_t m_clr = __riscv_vmsgt_vx_i32m4_b8(vdiff, jump_limit, vl);

            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1_m(m_clr, (uint8_t *)(flag + i), v0, vl);

            i += (int)vl;
        }
    }

    prefix[0] = (int)flag[0];
    for (i = 1; i < n; ++i) {
        prefix[i] = prefix[i - 1] + (int)flag[i];
    }

    return prefix[n - 1];
}
