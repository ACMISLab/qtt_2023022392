/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5407
 * Dataset record id: teacher::codenet_d715df57b9cbf8d0_variant_a::grounded_direct_v1
 * sample_id: codenet_d715df57b9cbf8d0_variant_a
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
int mode_with_stride(const int *input, int n, int stride, int *frequency) {
    if (frequency) {
        *frequency = 0;
    }
    if (!input || n <= 0 || stride <= 0) {
        return 0;
    }

    int best_value = *input;
    int best_count = 0;

    for (int i = 0; i < n; ++i) {
        int current = *(input + i * stride);
        int count = 0;

        for (int j = 0; j < n; ++j) {
            if (*(input + j * stride) == current) {
                ++count;
            }
        }

        if (count > best_count || (count == best_count && current < best_value)) {
            best_count = count;
            best_value = current;
        }
    }

    if (frequency) {
        *frequency = best_count;
    }
    return best_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mode_with_stride(const int *input, int n, int stride, int *frequency)
{
    if (frequency) {
        *frequency = 0;
    }
    if (!input || n <= 0 || stride <= 0) {
        return 0;
    }

    int best_value = *input;
    int best_count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ++i) {
        int current = *(input + i * stride);
        vint32m1_t vacc = vzero;

        const int32_t *base = (const int32_t *)input;
        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vals, current, vl);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vl);
            base += (ptrdiff_t)vl * (ptrdiff_t)stride;
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int count = __riscv_vmv_x_s_i32m1_i32(vred);

        if (count > best_count || (count == best_count && current < best_value)) {
            best_count = count;
            best_value = current;
        }
    }

    if (frequency) {
        *frequency = best_count;
    }
    return best_value;
}
