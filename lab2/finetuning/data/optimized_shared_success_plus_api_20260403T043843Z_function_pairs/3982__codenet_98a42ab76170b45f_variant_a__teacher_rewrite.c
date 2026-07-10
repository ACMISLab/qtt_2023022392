/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3982
 * Dataset record id: teacher::codenet_98a42ab76170b45f_variant_a::grounded_direct_v1
 * sample_id: codenet_98a42ab76170b45f_variant_a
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
int wildcard_stride_reduce(const int *data, int n, const char *pattern, int m, int stride, long long *result) {
    if (!data || !pattern || !result || n < 0 || m < 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int j = 0;
    int star = -1;
    int replay = 0;

    while (i < n) {
        int v = *(data + i);
        char symbol = (v > 0) ? 'P' : ((v < 0) ? 'N' : 'Z');

        if (j < m && (pattern[j] == symbol || pattern[j] == '?')) {
            i++;
            j++;
        } else if (j < m && pattern[j] == '*') {
            star = j;
            j++;
            replay = i;
        } else if (star >= 0) {
            replay++;
            i = replay;
            j = star + 1;
        } else {
            return 0;
        }
    }

    while (j < m) {
        if (pattern[j] != '*') {
            return 0;
        }
        j++;
    }

    long long acc = 0;
    int k = 0;
    while (k < n) {
        int val = *(data + k);
        if (val > 0) {
            acc += (long long)val;
        } else if (val < 0) {
            acc -= (long long)(-val);
        } else {
            acc += 1;
        }
        k += stride;
    }

    *result = acc;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int wildcard_stride_reduce(const int *data, int n, const char *pattern, int m, int stride, long long *result)
{
    if (!data || !pattern || !result || n < 0 || m < 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int j = 0;
    int star = -1;
    int replay = 0;

    while (i < n) {
        int v = data[i];
        char symbol = (v > 0) ? 'P' : ((v < 0) ? 'N' : 'Z');

        if (j < m && (pattern[j] == symbol || pattern[j] == '?')) {
            i++;
            j++;
        } else if (j < m && pattern[j] == '*') {
            star = j;
            j++;
            replay = i;
        } else if (star >= 0) {
            replay++;
            i = replay;
            j = star + 1;
        } else {
            return 0;
        }
    }

    while (j < m) {
        if (pattern[j] != '*') {
            return 0;
        }
        j++;
    }

    int count = 0;
    if (n > 0) {
        count = (n - 1) / stride + 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *base = (const int32_t *)data;

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0LL, vlmax);

    int processed = 0;
    while (processed < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
        ptrdiff_t offset = (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base + offset, byte_stride, vl);

        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vadd_vx_i32m1_m(is_zero, v, 1, vl);

        vint64m2_t w64 = __riscv_vsext_vf2_i64m2(v, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, w64, vl);

        processed += (int)vl;
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_s_x_i64m1(0LL, vlmax), vlmax);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    *result = acc;
    return 1;
}
