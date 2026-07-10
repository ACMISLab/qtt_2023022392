/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6309
 * Dataset record id: teacher::codenet_2eb9bcc228cdfa60_variant_a::skeleton_first_v1
 * sample_id: codenet_2eb9bcc228cdfa60_variant_a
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
int select_nondivisible_stride(const int *values, int n, int stride, int *selected, int selected_cap, long long *accum) {
    int kept = 0;
    long long total = 0;

    if (values == 0 || selected == 0 || accum == 0 || n <= 0 || stride <= 0 || selected_cap <= 0) {
        if (accum != 0) {
            *accum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int x = *(values + i);
        int keep = 1;

        for (int j = 0; j < kept; ++j) {
            int d = *(selected + j);
            if (d != 0 && x % d == 0) {
                keep = 0;
                break;
            }
        }

        if (keep) {
            if (kept < selected_cap) {
                *(selected + kept) = x;
                ++kept;
            }
            total += (long long)x * (i + 1);
        } else {
            total -= x;
        }
    }

    *accum = total;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_nondivisible_stride(const int *values, int n, int stride, int *selected,
                              int selected_cap, long long *accum)
{
    int kept = 0;
    long long total = 0;

    if (values == 0 || selected == 0 || accum == 0 || n <= 0 || stride <= 0 ||
        selected_cap <= 0) {
        if (accum != 0) {
            *accum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int x = values[i];
        int keep = 1;

        int j = 0;
        while (j < kept) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(kept - j));
            vint32m1_t vd = __riscv_vle32_v_i32m1(selected + j, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vd, 0, vl);

            vint32m1_t vx = __riscv_vmv_v_x_i32m1(x, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_nz, vx, vd, vl);

            vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_nz, m_eq0, vl);
            long first = __riscv_vfirst_m_b32(m_hit, vl);
            if (first >= 0) {
                keep = 0;
                break;
            }
            j += (int)vl;
        }

        if (keep) {
            if (kept < selected_cap) {
                selected[kept] = x;
                ++kept;
            }
            total += (long long)x * (long long)(i + 1);
        } else {
            total -= (long long)x;
        }
    }

    *accum = total;
    return kept;
}
