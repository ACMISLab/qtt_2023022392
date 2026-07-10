/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1195
 * Dataset record id: teacher::codenet_2aa3eb6f5b3d3920_variant_a::grounded_direct_v1
 * sample_id: codenet_2aa3eb6f5b3d3920_variant_a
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
int strided_insert_clamp_reduce(int *buffer, int count, int index, int new_value, int stride, int min_value) {
    if (buffer == 0 || count <= 0 || stride <= 0 || index < 0 || index >= count) {
        return 0;
    }

    for (int i = count - 1; i > index; --i) {
        buffer[i * stride] = buffer[(i - 1) * stride];
    }

    buffer[index * stride] = new_value;

    int total = 0;
    for (int i = 0; i < count; ++i) {
        int *cell = &buffer[i * stride];
        if (*cell < min_value) {
            *cell = min_value;
        }
        total += *cell;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_insert_clamp_reduce(int *buffer, int count, int index, int new_value, int stride, int min_value)
{
    if (buffer == 0 || count <= 0 || stride <= 0 || index < 0 || index >= count) {
        return 0;
    }

    for (int i = count - 1; i > index; --i) {
        ptrdiff_t dst_off = (ptrdiff_t)i * (ptrdiff_t)stride;
        ptrdiff_t src_off = (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;
        buffer[dst_off] = buffer[src_off];
    }

    buffer[(ptrdiff_t)index * (ptrdiff_t)stride] = new_value;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        int *base = buffer + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t clamped = __riscv_vmax_vx_i32m1(vs, min_value, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, clamped, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, clamped, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
