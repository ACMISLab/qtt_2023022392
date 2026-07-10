/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6489
 * Dataset record id: teacher::codenet_18dffe328388d4ed_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18dffe328388d4ed_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long weighted_strided_binomial_reduce(const int *arr, int n, int order, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || order < 0 || stride <= 0) {
        return 0;
    }

    unsigned long long coeff = 1;
    long long acc = 0;

    for (int i = 0; i <= order; ++i) {
        int idx = i * stride;
        if (idx >= n) {
            break;
        }

        int value = *(arr + idx);
        if (value >= pivot) {
            acc += (long long)coeff * (long long)(value - pivot);
        } else {
            acc -= (long long)coeff * (long long)(pivot - value);
        }

        if (i < order) {
            coeff = (coeff * (unsigned long long)(order - i)) / (unsigned long long)(i + 1);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long weighted_strided_binomial_reduce(const int *arr, int n, int order, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || order < 0 || stride <= 0) {
        return 0;
    }

    int max_i_by_n = (n - 1) / stride;
    int last_i = order < max_i_by_n ? order : max_i_by_n;
    int term_count = last_i + 1;
    if (term_count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)term_count);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    unsigned long long coeff = 1;
    int64_t coeff_buf[vlmax];

    for (int pos = 0; pos < term_count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(term_count - pos));

        for (size_t j = 0; j < vl; ++j) {
            int i_cur = pos + (int)j;
            coeff_buf[j] = (long long)coeff;
            if (i_cur < order) {
                coeff = (coeff * (unsigned long long)(order - i_cur)) / (unsigned long long)(i_cur + 1);
            }
        }

        const int32_t *base_ptr = (const int32_t *)(arr + (ptrdiff_t)pos * (ptrdiff_t)stride);
        vint32mf2_t vval32 = __riscv_vlse32_v_i32mf2(base_ptr, byte_stride, vl);
        vint64m1_t vval64 = __riscv_vsext_vf2_i64m1(vval32, vl);

        vint64m1_t vcoeff = __riscv_vle64_v_i64m1(coeff_buf, vl);
        vint64m1_t vdiff = __riscv_vadd_vx_i64m1(vval64, -(long long)pivot, vl);
        vint64m1_t vterm = __riscv_vmul_vv_i64m1(vdiff, vcoeff, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vterm, vl);

        pos += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
