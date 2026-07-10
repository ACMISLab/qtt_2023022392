/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3206
 * Dataset record id: teacher::codenet_796f8c42e20d9b3a_variant_a::grounded_direct_v1
 * sample_id: codenet_796f8c42e20d9b3a_variant_a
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
int stride_flagged_sum(const int *values, int n, int *flags) {
    if (n <= 0) return 0;

    for (int i = 0; i < n; ++i) {
        flags[i] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (flags[i] == 0) {
            int pivot = values[i];
            if (pivot <= 0) {
                flags[i] = -1;
                continue;
            }

            for (int j = i + i; j < n; j += i) {
                if (values[j] >= pivot) {
                    flags[j] = 1;
                } else if (flags[j] == 0) {
                    flags[j] = 2;
                }
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if (flags[i] == 0) {
            total += values[i];
        } else if (flags[i] == 2) {
            total -= values[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_flagged_sum(const int *values, int n, int *flags)
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(flags + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    for (int i = 2; i < n; ++i) {
        if (flags[i] == 0) {
            int pivot = values[i];
            if (pivot <= 0) {
                flags[i] = -1;
                continue;
            }

            for (int j = i + i; j < n; j += i) {
                if (values[j] >= pivot) {
                    flags[j] = 1;
                } else if (flags[j] == 0) {
                    flags[j] = 2;
                }
            }
        }
    }

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const size_t n_u = (size_t)n;
    for (size_t i = 0; i < n_u; i += vlmax) {
        size_t remain = n_u - i;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remain, vlmax);

        vint32m1_t vvals = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(values + i), vlmax);
        vint32m1_t vflags = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(flags + i), vlmax);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vflags, 0, vlmax);
        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vflags, 2, vlmax);
        m0 = __riscv_vmand_mm_b32(m0, m, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, m, vlmax);

        vacc = __riscv_vadd_vv_i32m1_m(m0, vacc, vvals, vlmax);
        vacc = __riscv_vsub_vv_i32m1_m(m2, vacc, vvals, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
