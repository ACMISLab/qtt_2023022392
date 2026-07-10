/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5038
 * Dataset record id: teacher::codenet_c559eed9c123b0e3_variant_a::grounded_direct_v1
 * sample_id: codenet_c559eed9c123b0e3_variant_a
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
void analyze_strided_runs(const int *data, int n, int stride, int low, int high,
                          int *best_start, int *best_len, long long *selected_sum) {
    int cur_start = -1;
    int cur_len = 0;
    long long cur_sum = 0;

    int chosen_start = -1;
    int chosen_len = 0;
    long long chosen_sum = 0;
    long long total = 0;

    if (n <= 0 || stride <= 0) {
        if (best_start) *best_start = -1;
        if (best_len) *best_len = 0;
        if (selected_sum) *selected_sum = 0;
        return;
    }

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (v >= low && v <= high) {
            total += v;
            if (cur_len == 0) cur_start = i;
            cur_len += 1;
            cur_sum += v;
        } else if (cur_len > 0) {
            if (cur_len > chosen_len || (cur_len == chosen_len && cur_sum > chosen_sum)) {
                chosen_len = cur_len;
                chosen_start = cur_start;
                chosen_sum = cur_sum;
            }
            cur_len = 0;
            cur_sum = 0;
        }
    }

    if (cur_len > 0) {
        if (cur_len > chosen_len || (cur_len == chosen_len && cur_sum > chosen_sum)) {
            chosen_len = cur_len;
            chosen_start = cur_start;
        }
    }

    if (best_start) *best_start = chosen_start;
    if (best_len) *best_len = chosen_len;
    if (selected_sum) *selected_sum = total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void analyze_strided_runs(const int *data, int n, int stride, int low, int high, int *best_start, int *best_len, long long *selected_sum)
{
    int cur_start = -1;
    int cur_len = 0;
    long long cur_sum = 0;

    int chosen_start = -1;
    int chosen_len = 0;
    long long chosen_sum = 0;
    long long total = 0;

    if (n <= 0 || stride <= 0) {
        if (best_start) *best_start = -1;
        if (best_len) *best_len = 0;
        if (selected_sum) *selected_sum = 0;
        return;
    }

    for (int i = 0; i < n; ++i) {
        int v = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v >= low && v <= high) {
            if (cur_len == 0) cur_start = i;
            cur_len += 1;
            cur_sum += (long long)v;
        } else if (cur_len > 0) {
            if (cur_len > chosen_len || (cur_len == chosen_len && cur_sum > chosen_sum)) {
                chosen_len = cur_len;
                chosen_start = cur_start;
                chosen_sum = cur_sum;
            }
            cur_len = 0;
            cur_sum = 0;
        }
    }

    {
        const size_t count = (size_t)n;
        const size_t vlmax = __riscv_vsetvl_e32m1(count);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t idx = 0;
        if (stride == 1) {
            for (; idx + vlmax <= count; idx += vlmax) {
                vint32m1_t v = __riscv_vle32_v_i32m1(data + idx, vlmax);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, low, vlmax);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, high, vlmax);
                vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);
                vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);
                vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vsel, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
            }

            const size_t rem = count - idx;
            if (rem) {
                vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(mrem, data + idx, vlmax);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, low, vlmax);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, high, vlmax);
                vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);
                m = __riscv_vmand_mm_b32(m, mrem, vlmax);
                vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);
                vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vsel, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
            }
        } else {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            for (; idx + vlmax <= count; idx += vlmax) {
                const int32_t *base = (const int32_t *)(data + (ptrdiff_t)idx * (ptrdiff_t)stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, low, vlmax);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, high, vlmax);
                vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);
                vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);
                vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vsel, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
            }

            const size_t rem = count - idx;
            if (rem) {
                vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                const int32_t *base = (const int32_t *)(data + (ptrdiff_t)idx * (ptrdiff_t)stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1_m(mrem, base, byte_stride, vlmax);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, low, vlmax);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, high, vlmax);
                vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);
                m = __riscv_vmand_mm_b32(m, mrem, vlmax);
                vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);
                vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vsel, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
            }
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (cur_len > 0) {
        if (cur_len > chosen_len || (cur_len == chosen_len && cur_sum > chosen_sum)) {
            chosen_len = cur_len;
            chosen_start = cur_start;
        }
    }

    if (best_start) *best_start = chosen_start;
    if (best_len) *best_len = chosen_len;
    if (selected_sum) *selected_sum = total;
}
