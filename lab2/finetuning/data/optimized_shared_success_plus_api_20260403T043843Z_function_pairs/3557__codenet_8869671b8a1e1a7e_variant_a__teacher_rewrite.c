/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3557
 * Dataset record id: teacher::codenet_8869671b8a1e1a7e_variant_a::grounded_direct_v1
 * sample_id: codenet_8869671b8a1e1a7e_variant_a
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
int suppress_multiples_reduce(int *state, const int *values, int n, int stride, int limit)
{
    if (!state || !values || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (state[i] > 0) {
            for (int j = i + i; j < n; j += i) {
                if (values[j] <= values[i] + limit) {
                    state[j] = 0;
                } else if (state[j] > 1) {
                    state[j] -= 1;
                }
            }
        }
    }

    int sum = 0;
    for (int p = 0; p < n; p += stride) {
        if (state[p] > 0) {
            sum += values[p];
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_multiples_reduce(int *state, const int *values, int n, int stride, int limit)
{
    if (!state || !values || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (state[i] > 0) {
            int start = i + i;
            if (start >= n) {
                continue;
            }

            int threshold = values[i] + limit;
            int count = ((n - 1) - start) / i + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                const int32_t *vbase = (const int32_t *)(values + start + k * i);
                int32_t *sbase = (int32_t *)(state + start + k * i);

                vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
                vint32m1_t vstate = __riscv_vlse32_v_i32m1(sbase, byte_stride, vl);

                vbool32_t m_zero = __riscv_vmsle_vx_i32m1_b32(vvals, threshold, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vstate, 1, vl);
                vbool32_t m_not_zero = __riscv_vmnot_m_b32(m_zero, vl);
                vbool32_t m_dec = __riscv_vmand_mm_b32(m_gt1, m_not_zero, vl);

                vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vstate, 0, m_zero, vl);
                vint32m1_t vdec = __riscv_vsub_vx_i32m1(vstate, 1, vl);
                vout = __riscv_vmerge_vvm_i32m1(vout, vdec, m_dec, vl);

                __riscv_vsse32_v_i32m1(sbase, byte_stride, vout, vl);
                k += (int)vl;
            }
        }
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *sbase = (const int32_t *)(state + k * stride);
        const int32_t *vbase = (const int32_t *)(values + k * stride);

        vint32m1_t vstate = __riscv_vlse32_v_i32m1(sbase, byte_stride, vl);
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vstate, 0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_pos, vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vsel, vl);

        k += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
