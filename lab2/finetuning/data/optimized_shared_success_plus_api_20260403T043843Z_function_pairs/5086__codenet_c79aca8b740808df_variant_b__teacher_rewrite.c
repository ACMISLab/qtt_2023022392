/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5086
 * Dataset record id: teacher::codenet_c79aca8b740808df_variant_b::grounded_direct_v1
 * sample_id: codenet_c79aca8b740808df_variant_b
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
int neighborhood_block_match_score(const int *a, const int *b, int rows, int cols, int lda, int ldb, int block_size) {
    int score = 0;
    if (!a || !b || rows < 3 || cols < 3 || lda < cols || ldb < cols) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 4;
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row_a = r * lda;
                int row_b = r * ldb;

                for (int c = bc; c < c_end; ++c) {
                    int idx_a = row_a + c;
                    int idx_b = row_b + c;

                    int center_diff = a[idx_a] - b[idx_b];
                    if (center_diff < 0) {
                        center_diff = -center_diff;
                    }

                    int neigh_a = a[idx_a - 1] + a[idx_a + 1] + a[idx_a - lda] + a[idx_a + lda];
                    int neigh_b = b[idx_b - 1] + b[idx_b + 1] + b[idx_b - ldb] + b[idx_b + ldb];
                    int neigh_diff = neigh_a - neigh_b;
                    if (neigh_diff < 0) {
                        neigh_diff = -neigh_diff;
                    }

                    if (center_diff <= 1 && neigh_diff <= 4) {
                        ++score;
                    }
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_block_match_score(const int *a, const int *b, int rows, int cols, int lda, int ldb, int block_size)
{
    if (!a || !b || rows < 3 || cols < 3 || lda < cols || ldb < cols) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 4;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row_a = r * lda;
                int row_b = r * ldb;

                for (int c = bc; c < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const int *a_center = a + row_a + c;
                    const int *b_center = b + row_b + c;

                    vint32m1_t va_center = __riscv_vle32_v_i32m1(a_center, vl);
                    vint32m1_t vb_center = __riscv_vle32_v_i32m1(b_center, vl);

                    vint32m1_t va_left = __riscv_vle32_v_i32m1(a_center - 1, vl);
                    vint32m1_t va_right = __riscv_vle32_v_i32m1(a_center + 1, vl);
                    vint32m1_t va_up = __riscv_vle32_v_i32m1(a_center - lda, vl);
                    vint32m1_t va_down = __riscv_vle32_v_i32m1(a_center + lda, vl);

                    vint32m1_t vb_left = __riscv_vle32_v_i32m1(b_center - 1, vl);
                    vint32m1_t vb_right = __riscv_vle32_v_i32m1(b_center + 1, vl);
                    vint32m1_t vb_up = __riscv_vle32_v_i32m1(b_center - ldb, vl);
                    vint32m1_t vb_down = __riscv_vle32_v_i32m1(b_center + ldb, vl);

                    vint32m1_t va_neigh = __riscv_vadd_vv_i32m1(va_left, va_right, vl);
                    va_neigh = __riscv_vadd_vv_i32m1(va_neigh, va_up, vl);
                    va_neigh = __riscv_vadd_vv_i32m1(va_neigh, va_down, vl);

                    vint32m1_t vb_neigh = __riscv_vadd_vv_i32m1(vb_left, vb_right, vl);
                    vb_neigh = __riscv_vadd_vv_i32m1(vb_neigh, vb_up, vl);
                    vb_neigh = __riscv_vadd_vv_i32m1(vb_neigh, vb_down, vl);

                    vint32m1_t vcenter_diff = __riscv_vsub_vv_i32m1(va_center, vb_center, vl);
                    vint32m1_t vcenter_sign = __riscv_vsra_vx_i32m1(vcenter_diff, 31, vl);
                    vcenter_diff = __riscv_vxor_vv_i32m1(vcenter_diff, vcenter_sign, vl);
                    vcenter_diff = __riscv_vsub_vv_i32m1(vcenter_diff, vcenter_sign, vl);

                    vint32m1_t vneigh_diff = __riscv_vsub_vv_i32m1(va_neigh, vb_neigh, vl);
                    vint32m1_t vneigh_sign = __riscv_vsra_vx_i32m1(vneigh_diff, 31, vl);
                    vneigh_diff = __riscv_vxor_vv_i32m1(vneigh_diff, vneigh_sign, vl);
                    vneigh_diff = __riscv_vsub_vv_i32m1(vneigh_diff, vneigh_sign, vl);

                    vbool32_t m_center_ok = __riscv_vmsle_vx_i32m1_b32(vcenter_diff, 1, vl);
                    vbool32_t m_neigh_ok = __riscv_vmsle_vx_i32m1_b32(vneigh_diff, 4, vl);
                    vbool32_t m_ok = __riscv_vmand_mm_b32(m_center_ok, m_neigh_ok, vl);

                    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
                    vcount = __riscv_vadd_vx_i32m1_m(m_ok, vcount, 1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcount, vl);

                    c += (int)vl;
                }
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
