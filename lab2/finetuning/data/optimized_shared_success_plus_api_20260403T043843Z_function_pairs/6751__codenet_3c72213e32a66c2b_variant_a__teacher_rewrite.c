/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6751
 * Dataset record id: teacher::codenet_3c72213e32a66c2b_variant_a::grounded_direct_v1
 * sample_id: codenet_3c72213e32a66c2b_variant_a
 * split: val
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
int stride_conditional_accumulate(int *values, const int *delta, const unsigned char *enabled, int n, int stride, int upper_bound) {
    if (!values || !delta || !enabled || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int lane = 0; lane < stride; ++lane) {
        for (int i = lane; i < n; i += stride) {
            int v = values[i];
            if (enabled[i]) {
                v += delta[i];
                if (v > upper_bound) {
                    v = upper_bound;
                }
            } else if (v > 0) {
                v -= 1;
            }
            values[i] = v;
            total += v;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_accumulate(int *values, const int *delta, const unsigned char *enabled, int n, int stride, int upper_bound)
{
    if (!values || !delta || !enabled || n <= 0 || stride <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        const vint32m1_t v_values = __riscv_vle32_v_i32m1(values + i, vl);
        const vint32m1_t v_delta = __riscv_vle32_v_i32m1(delta + i, vl);

        const vuint8mf4_t v_enabled = __riscv_vle8_v_u8mf4(enabled + i, vl);
        const vbool32_t m_enabled = __riscv_vmsne_vx_u8mf4_b32(v_enabled, 0, vl);

        vint32m1_t v_new = __riscv_vadd_vv_i32m1_m(m_enabled, v_values, v_delta, vl);
        v_new = __riscv_vmin_vx_i32m1_m(m_enabled, v_new, upper_bound, vl);

        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_new, 0, vl);
        const vbool32_t m_not_enabled = __riscv_vmnot_m_b32(m_enabled, vl);
        const vbool32_t m_dec = __riscv_vmand_mm_b32(m_pos, m_not_enabled, vl);
        v_new = __riscv_vadd_vx_i32m1_m(m_dec, v_new, -1, vl);

        __riscv_vse32_v_i32m1(values + i, v_new, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v_new, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int total = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        int v = values[i];
        if (enabled[i]) {
            v += delta[i];
            if (v > upper_bound) {
                v = upper_bound;
            }
        } else if (v > 0) {
            v -= 1;
        }
        values[i] = v;
        total += v;
    }

    return total;
}
