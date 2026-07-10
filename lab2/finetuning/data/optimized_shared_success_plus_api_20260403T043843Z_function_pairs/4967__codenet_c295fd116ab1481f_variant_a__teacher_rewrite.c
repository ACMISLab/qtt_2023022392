/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4967
 * Dataset record id: teacher::codenet_c295fd116ab1481f_variant_a::grounded_direct_v1
 * sample_id: codenet_c295fd116ab1481f_variant_a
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
int accumulate_conflict_penalty(const int *x, const int *y, int n, int stride, int *row_penalty) {
    int total = 0;
    for (int i = 0; i < n; ++i) {
        row_penalty[i] = 0;
    }
    for (int i = 0; i < n; ++i) {
        int xi = x[i * stride];
        int yi = y[i * stride];
        for (int j = i + 1; j < n; ++j) {
            int clash = 0;
            int dx = xi - x[j * stride];
            int dy = yi - y[j * stride];
            if (dx == 0 || dy == 0) {
                clash = 2;
            } else if (dx == dy || dx == -dy) {
                clash = 1;
            }
            if (clash > 0) {
                row_penalty[i] += clash;
                row_penalty[j] += clash;
                total += clash;
            }
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_conflict_penalty(const int *x, const int *y, int n, int stride, int *row_penalty)
{
    int total = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(row_penalty + i, vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int xi = x[(ptrdiff_t)i * (ptrdiff_t)stride];
        int yi = y[(ptrdiff_t)i * (ptrdiff_t)stride];

        int j = i + 1;
        if (j >= n) {
            continue;
        }

        size_t remaining = (size_t)(n - j);
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        size_t vlmax = vl;
        vint32m1_t sum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (j < n) {
            vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vxj =
                __riscv_vlse32_v_i32m1(x + (ptrdiff_t)j * (ptrdiff_t)stride, byte_stride, vl);
            vint32m1_t vyj =
                __riscv_vlse32_v_i32m1(y + (ptrdiff_t)j * (ptrdiff_t)stride, byte_stride, vl);

            vint32m1_t dx = __riscv_vrsub_vx_i32m1(vxj, xi, vl);
            vint32m1_t dy = __riscv_vrsub_vx_i32m1(vyj, yi, vl);

            vbool32_t m_dx0 = __riscv_vmseq_vx_i32m1_b32(dx, 0, vl);
            vbool32_t m_dy0 = __riscv_vmseq_vx_i32m1_b32(dy, 0, vl);
            vbool32_t m_axis = __riscv_vmor_mm_b32(m_dx0, m_dy0, vl);

            vint32m1_t neg_dy = __riscv_vrsub_vx_i32m1(dy, 0, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(dx, dy, vl);
            vbool32_t m_eq_neg = __riscv_vmseq_vv_i32m1_b32(dx, neg_dy, vl);
            vbool32_t m_diag = __riscv_vmor_mm_b32(m_eq, m_eq_neg, vl);
            m_diag = __riscv_vmand_mm_b32(m_diag, __riscv_vmnot_m_b32(m_axis, vl), vl);

            vint32m1_t clash = __riscv_vmv_v_x_i32m1(0, vl);
            clash = __riscv_vadd_vx_i32m1_m(m_axis, clash, 2, vl);
            clash = __riscv_vadd_vx_i32m1_m(m_diag, clash, 1, vl);

            vint32m1_t vpen = __riscv_vle32_v_i32m1(row_penalty + j, vl);
            vpen = __riscv_vadd_vv_i32m1(vpen, clash, vl);
            __riscv_vse32_v_i32m1(row_penalty + j, vpen, vl);

            sum_acc = __riscv_vadd_vv_i32m1(sum_acc, clash, vl);

            j += (int)vl;
        }

        vint32m1_t red =
            __riscv_vredsum_vs_i32m1_i32m1(sum_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int row_add = __riscv_vmv_x_s_i32m1_i32(red);
        row_penalty[i] += row_add;
        total += row_add;
    }

    return total;
}
