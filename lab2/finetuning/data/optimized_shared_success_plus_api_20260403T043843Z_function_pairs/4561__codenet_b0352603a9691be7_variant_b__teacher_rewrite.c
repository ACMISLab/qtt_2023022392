/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4561
 * Dataset record id: teacher::codenet_b0352603a9691be7_variant_b::grounded_direct_v1
 * sample_id: codenet_b0352603a9691be7_variant_b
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
int neighborhood_match_score(const int *mat_a, const int *mat_b, int rows, int cols) {
    int r, c, dr, dc;
    int score = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                if (mat_a[idx] == mat_b[idx]) {
                    score++;
                }
            }
        }
        return score;
    }

    for (r = 1; r < rows - 1; ++r) {
        for (c = 1; c < cols - 1; ++c) {
            int local_hit = 0;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    int idx = (r + dr) * cols + (c + dc);
                    if (mat_a[idx] == mat_b[idx]) {
                        local_hit++;
                    }
                }
            }
            if (local_hit >= 5) {
                score += local_hit;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_match_score(const int *mat_a, const int *mat_b, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (rows < 3 || cols < 3) {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(mat_a + idx), vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(mat_b + idx), vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            vsum = __riscv_vadd_vx_i32m1_m(meq, vsum, 1, vl);
            idx += (int)vl;
        }
    } else {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int *a_top = mat_a + (r - 1) * cols + (c - 1);
                const int *a_mid = mat_a + r * cols + (c - 1);
                const int *a_bot = mat_a + (r + 1) * cols + (c - 1);
                const int *b_top = mat_b + (r - 1) * cols + (c - 1);
                const int *b_mid = mat_b + r * cols + (c - 1);
                const int *b_bot = mat_b + (r + 1) * cols + (c - 1);

                vint32m1_t at0 = __riscv_vle32_v_i32m1((const int32_t *)(a_top + 0), vl);
                vint32m1_t at1 = __riscv_vle32_v_i32m1((const int32_t *)(a_top + 1), vl);
                vint32m1_t at2 = __riscv_vle32_v_i32m1((const int32_t *)(a_top + 2), vl);
                vint32m1_t am0 = __riscv_vle32_v_i32m1((const int32_t *)(a_mid + 0), vl);
                vint32m1_t am1 = __riscv_vle32_v_i32m1((const int32_t *)(a_mid + 1), vl);
                vint32m1_t am2 = __riscv_vle32_v_i32m1((const int32_t *)(a_mid + 2), vl);
                vint32m1_t ab0 = __riscv_vle32_v_i32m1((const int32_t *)(a_bot + 0), vl);
                vint32m1_t ab1 = __riscv_vle32_v_i32m1((const int32_t *)(a_bot + 1), vl);
                vint32m1_t ab2 = __riscv_vle32_v_i32m1((const int32_t *)(a_bot + 2), vl);

                vint32m1_t bt0 = __riscv_vle32_v_i32m1((const int32_t *)(b_top + 0), vl);
                vint32m1_t bt1 = __riscv_vle32_v_i32m1((const int32_t *)(b_top + 1), vl);
                vint32m1_t bt2 = __riscv_vle32_v_i32m1((const int32_t *)(b_top + 2), vl);
                vint32m1_t bm0 = __riscv_vle32_v_i32m1((const int32_t *)(b_mid + 0), vl);
                vint32m1_t bm1 = __riscv_vle32_v_i32m1((const int32_t *)(b_mid + 1), vl);
                vint32m1_t bm2 = __riscv_vle32_v_i32m1((const int32_t *)(b_mid + 2), vl);
                vint32m1_t bb0 = __riscv_vle32_v_i32m1((const int32_t *)(b_bot + 0), vl);
                vint32m1_t bb1 = __riscv_vle32_v_i32m1((const int32_t *)(b_bot + 1), vl);
                vint32m1_t bb2 = __riscv_vle32_v_i32m1((const int32_t *)(b_bot + 2), vl);

                vbool32_t eq0 = __riscv_vmseq_vv_i32m1_b32(at0, bt0, vl);
                vbool32_t eq1 = __riscv_vmseq_vv_i32m1_b32(at1, bt1, vl);
                vbool32_t eq2 = __riscv_vmseq_vv_i32m1_b32(at2, bt2, vl);
                vbool32_t eq3 = __riscv_vmseq_vv_i32m1_b32(am0, bm0, vl);
                vbool32_t eq4 = __riscv_vmseq_vv_i32m1_b32(am1, bm1, vl);
                vbool32_t eq5 = __riscv_vmseq_vv_i32m1_b32(am2, bm2, vl);
                vbool32_t eq6 = __riscv_vmseq_vv_i32m1_b32(ab0, bb0, vl);
                vbool32_t eq7 = __riscv_vmseq_vv_i32m1_b32(ab1, bb1, vl);
                vbool32_t eq8 = __riscv_vmseq_vv_i32m1_b32(ab2, bb2, vl);

                vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq0, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq1, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq2, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq3, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq4, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq5, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq6, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq7, vhit, 1, vl);
                vhit = __riscv_vadd_vx_i32m1_m(eq8, vhit, 1, vl);

                vbool32_t m_ge5 = __riscv_vmsgt_vx_i32m1_b32(vhit, 4, vl);
                vsum = __riscv_vadd_vv_i32m1_m(m_ge5, vsum, vhit, vl);

                c += (int)vl;
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
