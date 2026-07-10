/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5316
 * Dataset record id: teacher::codenet_d3590a3a42a8e167_variant_a::grounded_direct_v1
 * sample_id: codenet_d3590a3a42a8e167_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_counter_and_strided_sum(int *values, const int *limits, int n, int step, int threshold, int *wrapped)
{
    if (!values || !limits || !wrapped || n <= 0 || step <= 0) {
        return -1;
    }

    int carry = 1;
    for (int i = n - 1; i >= 0 && carry; --i) {
        int next = values[i] + carry;
        if (next > limits[i]) {
            values[i] = 0;
        } else {
            values[i] = next;
            carry = 0;
        }
    }

    *wrapped = carry;

    int sum = 0;
    for (int i = 0; i < n; i += step) {
        int *cell = values + i;
        if (*cell < threshold) {
            *cell += threshold - *cell;
        } else if (((i / step) & 1) == 1) {
            *cell -= threshold / 2;
            if (*cell < 0) {
                *cell = 0;
            }
        }
        sum += *cell;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_counter_and_strided_sum(int *values, const int *limits, int n, int step, int threshold, int *wrapped)
{
    if (!values || !limits || !wrapped || n <= 0 || step <= 0) {
        return -1;
    }

    int carry = 1;
    for (int i = n - 1; i >= 0 && carry; --i) {
        int next = values[i] + carry;
        if (next > limits[i]) {
            values[i] = 0;
        } else {
            values[i] = next;
            carry = 0;
        }
    }

    *wrapped = carry;

    int count = 1 + (n - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    int half = threshold / 2;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t j = 0; j < (size_t)count; j += vlmax) {
        size_t remaining = (size_t)count - j;
        vbool32_t m_rem = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vlmax);

        int *base = values + (ptrdiff_t)j * (ptrdiff_t)step;
        vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(m_rem, base, byte_stride, vlmax);

        vint32m1_t vout = __riscv_vmax_vx_i32m1(vvals, threshold, vlmax);

        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vlmax);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vindex, 1u, vlmax);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vlmax);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vvals, threshold, vlmax);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_odd, m_ge, vlmax);
        m_sub = __riscv_vmand_mm_b32(m_sub, m_rem, vlmax);

        vout = __riscv_vsub_vx_i32m1_m(m_sub, vout, half, vlmax);
        vout = __riscv_vmax_vx_i32m1_m(m_sub, vout, 0, vlmax);

        __riscv_vsse32_v_i32m1_m(m_rem, base, byte_stride, vout, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_rem, vacc, vout, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
