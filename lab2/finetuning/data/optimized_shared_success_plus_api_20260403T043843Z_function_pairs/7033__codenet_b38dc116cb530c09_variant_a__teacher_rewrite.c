/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7033
 * Dataset record id: teacher::codenet_b38dc116cb530c09_variant_a::grounded_direct_v1
 * sample_id: codenet_b38dc116cb530c09_variant_a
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
int build_strided_sum_histogram(const int *data, int n, int stride, int *hist, int hist_len)
{
    if (data == 0 || hist == 0 || n <= 0 || hist_len <= 0) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < hist_len; ++i) {
        hist[i] = 0;
    }

    int reduction = 0;
    for (int base = 0; base + 3 * stride < n; base += stride) {
        const int *p = data + base;
        int total = p[0] + p[stride] + p[2 * stride] + p[3 * stride];

        int bin = total;
        if (bin < 0) {
            bin = -bin;
        }
        bin %= hist_len;

        if ((total & 1) == 0) {
            hist[bin] += 1;
            reduction += total;
        } else {
            hist[bin] += 2;
            reduction -= p[stride] - p[2 * stride];
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_sum_histogram(const int *data, int n, int stride, int *hist, int hist_len)
{
    if (data == 0 || hist == 0 || n <= 0 || hist_len <= 0) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < hist_len;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(hist_len - i));
        __riscv_vse32_v_i32m8(hist + i, __riscv_vmv_v_x_i32m8(0, vl), vl);
        i += (int)vl;
    }

    for (int base = 0; base + 3 * stride < n; base += stride) {
        const int *p = data + base;
        int total = p[0] + p[stride] + p[2 * stride] + p[3 * stride];

        int bin = total;
        if (bin < 0) {
            bin = -bin;
        }
        bin %= hist_len;

        if ((total & 1) == 0) {
            hist[bin] += 1;
        } else {
            hist[bin] += 2;
        }
    }

    long long span = (long long)n - 1LL - 3LL * (long long)stride;
    int count = 0;
    if (span >= 0) {
        count = (int)(span / (long long)stride) + 1;
    }

    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base_ptr = data + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(base_ptr + stride, byte_stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(base_ptr + 2 * stride, byte_stride, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(base_ptr + 3 * stride, byte_stride, vl);

        vint32m1_t total_v =
            __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), __riscv_vadd_vv_i32m1(v2, v3, vl), vl);

        vbool32_t even_mask =
            __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(total_v, 1, vl), 0, vl);

        vint32m1_t odd_contrib = __riscv_vsub_vv_i32m1(v2, v1, vl);
        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(odd_contrib, total_v, even_mask, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);
        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
