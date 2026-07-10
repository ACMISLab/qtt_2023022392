/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7115
 * Dataset record id: teacher::codenet_d64178a6fa7f1e6c_variant_a::grounded_direct_v1
 * sample_id: codenet_d64178a6fa7f1e6c_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int count_digits_stride_sum(const int *arr, int n, int stride) {
    int i = 0;
    int total = 0;
    if (stride <= 0) stride = 1;
    while (i < n) {
        int v = *(arr + i);
        unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
        if (u == 0u) {
            total += 1;
        } else {
            int count = 0;
            while (u >= 10u) {
                u /= 10u;
                count++;
            }
            total += count + 1;
        }
        i += stride;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digits_stride_sum(const int *arr, int n, int stride)
{
    if (stride <= 0) {
        stride = 1;
    }
    if (n <= 0) {
        return 0;
    }

    const int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        const vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        const vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
        const vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
        const vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m;
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

        v_acc = __riscv_vadd_vv_i32m1(v_acc, digits, vl);
        i += (int)vl;
    }

    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    const vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl1);
    const vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v0, vlmax);
    int32_t total;
    __riscv_vse32_v_i32m1(&total, v_sum, vl1);
    return (int)total;
}
