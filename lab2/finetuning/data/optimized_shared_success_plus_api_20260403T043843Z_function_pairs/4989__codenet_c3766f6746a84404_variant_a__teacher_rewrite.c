/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4989
 * Dataset record id: teacher::codenet_c3766f6746a84404_variant_a::grounded_direct_v1
 * sample_id: codenet_c3766f6746a84404_variant_a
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
int gather_positive_gaps(const int *values, int n, int stride, int baseline, int *gaps, int *gap_sum)
{
    if (!values || !gaps || n <= 0 || stride <= 0) {
        if (gap_sum) {
            *gap_sum = 0;
        }
        return 0;
    }

    int count = 0;
    int sum = 0;
    for (int i = 0, pos = 0; i < n; ++i, pos += stride) {
        int diff = values[pos] - baseline;
        if (diff > 0) {
            gaps[count] = diff;
            sum += diff;
            ++count;
        }
    }

    if (gap_sum) {
        *gap_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_positive_gaps(const int *values, int n, int stride, int baseline, int *gaps, int *gap_sum)
{
    if (!values || !gaps || n <= 0 || stride <= 0) {
        if (gap_sum) {
            *gap_sum = 0;
        }
        return 0;
    }

    int count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl_step = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_step);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, baseline, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
        size_t n_pos = __riscv_vcpop_m_b32(m_pos, vl);

        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdiff, 0, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vpos, vl);

        if (n_pos) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vdiff, m_pos, vl);
            __riscv_vse32_v_i32m1((int32_t *)(gaps + count), packed, n_pos);
            count += (int)n_pos;
        }

        i += (int)vl;
    }

    if (gap_sum) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_step);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl_step);
        *gap_sum = __riscv_vmv_x_s_i32m1_i32(red);
    }
    return count;
}
