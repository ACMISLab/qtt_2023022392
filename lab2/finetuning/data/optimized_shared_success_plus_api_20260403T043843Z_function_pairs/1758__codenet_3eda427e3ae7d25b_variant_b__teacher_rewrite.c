/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1758
 * Dataset record id: teacher::codenet_3eda427e3ae7d25b_variant_b::grounded_direct_v1
 * sample_id: codenet_3eda427e3ae7d25b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int count_neighbor_matches(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b) {
    int total = 0;
    for (int r = 0; r < rows; ++r) {
        const int *row_a = a + r * stride_a;
        for (int c = 0; c < cols; ++c) {
            int v = row_a[c];
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_b = b + rr * stride_b;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    if (v == row_b[cc]) {
                        total++;
                    }
                }
            }
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighbor_matches(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b)
{
    int total = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows > 2 && cols > 2) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            const int *row_a = a + r * stride_a;
            const int *row_bm = b + (r - 1) * stride_b;
            const int *row_b0 = b + r * stride_b;
            const int *row_bp = b + (r + 1) * stride_b;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t va = __riscv_vle32_v_i32m1(row_a + c, vl);
                vint32m1_t vb_m_l = __riscv_vle32_v_i32m1(row_bm + c - 1, vl);
                vint32m1_t vb_m_c = __riscv_vle32_v_i32m1(row_bm + c, vl);
                vint32m1_t vb_m_r = __riscv_vle32_v_i32m1(row_bm + c + 1, vl);
                vint32m1_t vb_0_l = __riscv_vle32_v_i32m1(row_b0 + c - 1, vl);
                vint32m1_t vb_0_r = __riscv_vle32_v_i32m1(row_b0 + c + 1, vl);
                vint32m1_t vb_p_l = __riscv_vle32_v_i32m1(row_bp + c - 1, vl);
                vint32m1_t vb_p_c = __riscv_vle32_v_i32m1(row_bp + c, vl);
                vint32m1_t vb_p_r = __riscv_vle32_v_i32m1(row_bp + c + 1, vl);

                vbool32_t m_m_l = __riscv_vmseq_vv_i32m1_b32(va, vb_m_l, vl);
                vbool32_t m_m_c = __riscv_vmseq_vv_i32m1_b32(va, vb_m_c, vl);
                vbool32_t m_m_r = __riscv_vmseq_vv_i32m1_b32(va, vb_m_r, vl);
                vbool32_t m_0_l = __riscv_vmseq_vv_i32m1_b32(va, vb_0_l, vl);
                vbool32_t m_0_r = __riscv_vmseq_vv_i32m1_b32(va, vb_0_r, vl);
                vbool32_t m_p_l = __riscv_vmseq_vv_i32m1_b32(va, vb_p_l, vl);
                vbool32_t m_p_c = __riscv_vmseq_vv_i32m1_b32(va, vb_p_c, vl);
                vbool32_t m_p_r = __riscv_vmseq_vv_i32m1_b32(va, vb_p_r, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m_m_l, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_m_c, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_m_r, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_0_l, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_0_r, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_p_l, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_p_c, vl), vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vvm_i32m1(vzero, vone, m_p_r, vl), vl);

                vint64m2_t vcnt64 = __riscv_vwcvt_x_x_v_i64m2(vcnt, vl);
                vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vcnt64, vl);

                c += (int)vl;
            }
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        int64_t interior_sum = 0;
        __riscv_vse64_v_i64m1(&interior_sum, red, 1);
        total += (int)interior_sum;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_a = a + r * stride_a;
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }
            int v = row_a[c];
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_b = b + rr * stride_b;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    if (v == row_b[cc]) {
                        ++total;
                    }
                }
            }
        }
    }

    return total;
}
