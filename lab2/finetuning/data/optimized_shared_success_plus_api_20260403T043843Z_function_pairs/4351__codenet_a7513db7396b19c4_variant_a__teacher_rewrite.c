/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4351
 * Dataset record id: teacher::codenet_a7513db7396b19c4_variant_a::grounded_direct_v1
 * sample_id: codenet_a7513db7396b19c4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_conditional_product_mod(const int *arr, int n, int r, int stride, int p) {
    if (arr == 0 || n <= 0 || r <= 0 || stride <= 0 || p <= 1) {
        return 0;
    }

    long long result = 1;
    int picked = 0;

    for (int i = 0; i < n && picked < r; i += stride) {
        int x = arr[i];
        if (x > picked) {
            result = (result * (long long)(x - picked)) % (long long)p;
            picked++;
        }
    }

    if (picked < r) {
        return 0;
    }

    return (int)result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_product_mod(const int *arr, int n, int r, int stride, int p)
{
    if (arr == 0 || n <= 0 || r <= 0 || stride <= 0 || p <= 1) {
        return 0;
    }

    long long result = 1;
    int picked = 0;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count && picked < r; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, picked, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first < 0) {
            i += (int)vl;
            continue;
        }

        vint32m1_t vsel = __riscv_vslidedown_vx_i32m1(vs, (size_t)first, vl);
        int x = __riscv_vmv_x_s_i32m1_i32(vsel);

        result = (result * (long long)(x - picked)) % (long long)p;
        picked++;
        i += (int)first + 1;
    }

    if (picked < r) {
        return 0;
    }

    return (int)result;
}
