/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1504
 * Dataset record id: teacher::codenet_35df9e019e2d77f1_variant_a::grounded_direct_v1
 * sample_id: codenet_35df9e019e2d77f1_variant_a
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
int build_strided_prefix_score(const int *values, int n, int max_step, unsigned char *active, int *prefix_active) {
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = (values[i] >= 0) ? 1u : 0u;
        prefix_active[i] = 0;
    }

    for (int step = 2; step <= max_step; ++step) {
        for (int j = step; j < n; j += step) {
            int cur = values[j];
            int prev = values[j - step];

            if (cur <= prev) {
                active[j] = 0;
            } else if ((j + step) < n && cur <= values[j + step]) {
                active[j] = 0;
            }

            if (((j / step) & 1) && (j + 1) < n && values[j + 1] < cur) {
                active[j + 1] = 0;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            ++running;
        }
        prefix_active[i] = running;
    }

    int stride_score = 0;
    for (int i = 0; i < n; i += 3) {
        if (active[i]) {
            stride_score += values[i];
        }
    }

    return stride_score + running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix_score(const int *values, int n, int max_step, unsigned char *active, int *prefix_active)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = (values[i] >= 0) ? 1u : 0u;
        prefix_active[i] = 0;
    }

    for (int step = 2; step <= max_step; ++step) {
        for (int j = step; j < n; j += step) {
            int cur = values[j];
            int prev = values[j - step];

            if (cur <= prev) {
                active[j] = 0;
            } else if ((j + step) < n && cur <= values[j + step]) {
                active[j] = 0;
            }

            if (((j / step) & 1) && (j + 1) < n && values[j + 1] < cur) {
                active[j + 1] = 0;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint8m1_t a8 = __riscv_vle8_v_u8m1((const uint8_t *)(active + i), vl);
        vuint16m2_t a16 = __riscv_vwcvtu_x_x_v_u16m2(a8, vl);
        vuint32m4_t a32 = __riscv_vwcvtu_x_x_v_u32m4(a16, vl);

        vuint32m4_t prefix = a32;
        vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0, vl);

        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vuint32m4_t shifted = __riscv_vslideup_vx_u32m4(vzero, prefix, shift, vl);
            prefix = __riscv_vadd_vv_u32m4(prefix, shifted, vl);
        }

        if (running) {
            vuint32m4_t vrun = __riscv_vmv_v_x_u32m4((uint32_t)running, vl);
            prefix = __riscv_vadd_vv_u32m4(prefix, vrun, vl);
        }

        __riscv_vse32_v_u32m4((uint32_t *)(prefix_active + i), prefix, vl);

        vuint32m4_t vlast = __riscv_vslidedown_vx_u32m4(prefix, vl - 1, vl);
        running = (int)__riscv_vmv_x_s_u32m4_u32(vlast);

        i += (int)vl;
    }

    int stride_score = 0;
    for (int i = 0; i < n; i += 3) {
        if (active[i]) {
            stride_score += values[i];
        }
    }

    return stride_score + running;
}
