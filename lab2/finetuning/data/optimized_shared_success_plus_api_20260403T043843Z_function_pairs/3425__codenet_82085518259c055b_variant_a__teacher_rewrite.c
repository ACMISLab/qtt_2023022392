/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3425
 * Dataset record id: teacher::codenet_82085518259c055b_variant_a::grounded_direct_v1
 * sample_id: codenet_82085518259c055b_variant_a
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
int count_strided_close_pairs(const int *a, int n, const int *b, int m, int stride, int tolerance) {
    if (n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        int local = 0;
        int ai = a[i];

        for (int j = 0; j < m; j += stride) {
            const int *pb = b + j;
            int diff = ai - *pb;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= tolerance) {
                local += (tolerance - diff + 1);
            }
        }

        if (local > 0) {
            score += local;
        } else if ((ai & 1) != 0) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_close_pairs(const int *a, int n, const int *b, int m, int stride, int tolerance)
{
    if (n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int score = 0;
    int count = (m + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);

    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(b + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);
            vint32m1_t vtol1 = __riscv_vmv_v_x_i32m1(tolerance + 1, vl);
            vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vtol1, vabs, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m_le, vacc, vcontrib, vl);

            k += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int local = 0;
        __riscv_vse32_v_i32m1(&local, vsum, 1);

        if (local > 0) {
            score += local;
        } else if ((ai & 1) != 0) {
            score -= 1;
        }
    }

    return score;
}
