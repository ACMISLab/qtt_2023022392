/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0426
 * Dataset record id: teacher::codenet_09d3fa961f65bce8_variant_a::grounded_direct_v1
 * sample_id: codenet_09d3fa961f65bce8_variant_a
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
int accumulate_strided_segments(const int *data, int n, int d, int threshold, int *state) {
    if (data == 0 || state == 0 || n <= 2 || d <= 0) {
        return 0;
    }

    int sum = 0;
    for (int i = d; i + d < n; i += d) {
        int base = *(data + i);
        int diff = *(data + i + d) - *(data + i - d);
        int contrib = d * (base + diff);

        if (contrib > threshold) {
            sum += contrib;
            state[i] = 1;
        } else if (contrib < -threshold) {
            sum -= contrib;
            state[i] = -1;
        } else {
            state[i] = 0;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_segments(const int *data, int n, int d, int threshold, int *state)
{
    if (data == 0 || state == 0 || n <= 2 || d <= 0) {
        return 0;
    }

    int sum = 0;

    uintptr_t data_begin = (uintptr_t)(const void *)data;
    uintptr_t data_end = data_begin + (uintptr_t)((size_t)n * sizeof(int));
    uintptr_t state_begin = (uintptr_t)(void *)state;
    uintptr_t state_end = state_begin + (uintptr_t)((size_t)n * sizeof(int));

    if (state_end <= data_begin || data_end <= state_begin) {
        const int steps = (n - d - 1) / d;
        if (steps > 0) {
            const ptrdiff_t stride_bytes = (ptrdiff_t)d * (ptrdiff_t)sizeof(int);
            const int neg_threshold = -threshold;
            int k = 1;

            while (k <= steps) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - k + 1));

                const int *basep = data + k * d;
                vint32m1_t vbase =
                    __riscv_vlse32_v_i32m1((const int32_t *)basep, stride_bytes, vl);
                vint32m1_t vnext =
                    __riscv_vlse32_v_i32m1((const int32_t *)(basep + d), stride_bytes, vl);
                vint32m1_t vprev =
                    __riscv_vlse32_v_i32m1((const int32_t *)(basep - d), stride_bytes, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnext, vprev, vl);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vbase, vdiff, vl);
                vint32m1_t vcontrib = __riscv_vmul_vx_i32m1(vtmp, d, vl);

                vbool32_t m_pos =
                    __riscv_vmsgt_vx_i32m1_b32(vcontrib, threshold, vl);
                vbool32_t m_neg =
                    __riscv_vmslt_vx_i32m1_b32(vcontrib, neg_threshold, vl);

                vint32m1_t vstate = __riscv_vmv_v_x_i32m1(0, vl);
                vstate = __riscv_vmerge_vxm_i32m1(vstate, -1, m_neg, vl);
                vstate = __riscv_vmerge_vxm_i32m1(vstate, 1, m_pos, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(state + k * d),
                                      stride_bytes,
                                      vstate,
                                      vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vcontrib, vl);
                vint32m1_t vsum = vzero;
                vsum = __riscv_vmerge_vvm_i32m1(vsum, vneg, m_neg, vl);
                vsum = __riscv_vmerge_vvm_i32m1(vsum, vcontrib, m_pos, vl);

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                sum += __riscv_vmv_x_s_i32m1_i32(vred);

                k += (int)vl;
            }
            return sum;
        }
    }

    for (int i = d; i + d < n; i += d) {
        int base = *(data + i);
        int diff = *(data + i + d) - *(data + i - d);
        int contrib = d * (base + diff);

        if (contrib > threshold) {
            sum += contrib;
            state[i] = 1;
        } else if (contrib < -threshold) {
            sum -= contrib;
            state[i] = -1;
        } else {
            state[i] = 0;
        }
    }

    return sum;
}
