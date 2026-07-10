/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6511
 * Dataset record id: teacher::codenet_1b285ac94af05bfc_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1b285ac94af05bfc_variant_a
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
int shrink_stride_reduce(const int *arr, int n, int stride, int p, int gate) {
    if (arr == 0 || n <= 0 || stride <= 0 || p <= 1) {
        return 0;
    }

    int width = n;
    int total = 0;

    while (width > 0) {
        int i = 0;
        int partial = 0;

        while (i < width) {
            int v = *(arr + i * stride);
            if (v >= gate) {
                partial += (v - gate);
            } else {
                partial -= (gate - v);
            }
            i++;
        }

        total += partial;
        width /= p;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shrink_stride_reduce(const int *arr, int n, int stride, int p, int gate)
{
    if (arr == 0 || n <= 0 || stride <= 0 || p <= 1) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int width = n;
    int total = 0;

    while (width > 0) {
        int i = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - i));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + (size_t)i * (size_t)stride, byte_stride, vl);
            vint32m1_t vd = __riscv_vsub_vx_i32m1(vs, gate, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            i += (int)vl;
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        total += __riscv_vmv_x_s_i32m1_i32(vred);
        width /= p;
    }

    return total;
}
