/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6874
 * Dataset record id: teacher::codenet_6ead31fbf0e54cdc_simple_seed::grounded_direct_v1
 * sample_id: codenet_6ead31fbf0e54cdc_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double codenet_simple_seed_fp_v1(int c, int d, int f,
                                unsigned char *restrict sugar_flags,
                                float *restrict sugar_values,
                                int buf_len)
{
    if (!sugar_flags || !sugar_values || c < 0 || d < 0 || f < 0 || buf_len <= f) {
        return -1.0;
    }

    //sugar
    for (int i = 0; i <= 3000; ++i) {
        const int base = c * i;

        int j_limit;
        if (d > 0) {
            if (base > f) {
                j_limit = -1;
            } else {
                j_limit = (f - base) / d;
                if (j_limit > 3000) j_limit = 3000;
            }
        } else {
            j_limit = (base > f) ? -1 : 3000;
        }

        for (int j = 0; j <= j_limit; ++j) {
            const int s = base + d * j;
            sugar_flags[s] = 1u;
            sugar_values[s] = (float)s;
        }
    }

    double maxratio = -1.0;
    return maxratio;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(int c, int d, int f, unsigned char *restrict sugar_flags, float *restrict sugar_values, int buf_len)
{
    if (!sugar_flags || !sugar_values || c < 0 || d < 0 || f < 0 || buf_len <= f) {
        return -1.0;
    }

    for (int i = 0; i <= 3000; ++i) {
        const int base = c * i;

        int j_limit;
        if (d > 0) {
            if (base > f) {
                j_limit = -1;
            } else {
                j_limit = (f - base) / d;
                if (j_limit > 3000) j_limit = 3000;
            }
        } else {
            j_limit = (base > f) ? -1 : 3000;
        }

        if (j_limit < 0) continue;

        if (d == 0) {
            sugar_flags[base] = 1u;
            sugar_values[base] = (float)base;
            continue;
        }

        const int n = j_limit + 1;
        const ptrdiff_t flag_stride = (ptrdiff_t)d;
        const ptrdiff_t value_stride = (ptrdiff_t)d * (ptrdiff_t)sizeof(float);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vuint32m1_t off = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vj = __riscv_vadd_vx_u32m1(off, (uint32_t)j, vl);
            vuint32m1_t vs = __riscv_vmul_vx_u32m1(vj, (uint32_t)d, vl);
            vs = __riscv_vadd_vx_u32m1(vs, (uint32_t)base, vl);

            vfloat32m1_t vf = __riscv_vfcvt_f_xu_v_f32m1(vs, vl);

            const int s0 = base + d * j;
            __riscv_vsse32_v_f32m1(sugar_values + s0, value_stride, vf, vl);

            (void)__riscv_vsetvl_e8m1(vl);
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vsse8_v_u8m1(sugar_flags + s0, flag_stride, ones, vl);

            j += (int)vl;
        }
    }

    return -1.0;
}
