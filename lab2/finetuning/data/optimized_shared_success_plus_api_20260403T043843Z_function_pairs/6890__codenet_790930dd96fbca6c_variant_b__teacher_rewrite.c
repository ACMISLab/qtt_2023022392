/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6890
 * Dataset record id: teacher::codenet_790930dd96fbca6c_variant_b::grounded_direct_v1
 * sample_id: codenet_790930dd96fbca6c_variant_b
 * split: val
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
int collect_unique_block_signatures(int rows, int cols,
                                    const int matrix[rows][cols],
                                    int block_h, int block_w,
                                    int target_sum,
                                    int max_signatures,
                                    int signatures[max_signatures][4]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_signatures <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int count = 0;
    int row_cut = (block_h + 1) / 2;
    int col_cut = (block_w + 1) / 2;

    for (int r0 = 0; r0 + block_h <= rows; ++r0) {
        for (int c0 = 0; c0 + block_w <= cols; ++c0) {
            int sum = 0;
            int quad[4] = {0, 0, 0, 0};

            for (int r = 0; r < block_h; ++r) {
                for (int c = 0; c < block_w; ++c) {
                    int v = matrix[r0 + r][c0 + c];
                    sum += v;

                    int q = (r >= row_cut ? 2 : 0) + (c >= col_cut ? 1 : 0);
                    quad[q] += v;
                }
            }

            if (sum != target_sum) {
                continue;
            }

            for (int i = 0; i < 3; ++i) {
                int max_idx = i;
                for (int j = i + 1; j < 4; ++j) {
                    if (quad[j] > quad[max_idx]) {
                        max_idx = j;
                    }
                }
                if (max_idx != i) {
                    int t = quad[i];
                    quad[i] = quad[max_idx];
                    quad[max_idx] = t;
                }
            }

            int duplicated = 0;
            for (int i = 0; i < count; ++i) {
                int same = 1;
                for (int k = 0; k < 4; ++k) {
                    if (signatures[i][k] != quad[k]) {
                        same = 0;
                        break;
                    }
                }
                if (same) {
                    duplicated = 1;
                    break;
                }
            }

            if (!duplicated) {
                for (int k = 0; k < 4; ++k) {
                    signatures[count][k] = quad[k];
                }
                ++count;
                if (count == max_signatures) {
                    return count;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_unique_block_signatures(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int target_sum, int max_signatures, int signatures[max_signatures][4])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_signatures <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int count = 0;
    int row_cut = (block_h + 1) / 2;
    int col_cut = (block_w + 1) / 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t mall = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)-1, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r0 = 0; r0 + block_h <= rows; ++r0) {
        for (int c0 = 0; c0 + block_w <= cols; ++c0) {
            vint32m1_t vq0 = vzero;
            vint32m1_t vq1 = vzero;
            vint32m1_t vq2 = vzero;
            vint32m1_t vq3 = vzero;

            for (int r = 0; r < block_h; ++r) {
                const int32_t *row_ptr = (const int32_t *)&matrix[r0 + r][c0];
                const int is_bottom = (r >= row_cut);

                for (int c = 0; c < col_cut; c += (int)vlmax) {
                    const int rem = col_cut - c;
                    const vbool32_t m = ((size_t)rem >= vlmax) ? mall
                                                               : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + c, vlmax);
                    v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
                    if (is_bottom) {
                        vq2 = __riscv_vadd_vv_i32m1(vq2, v, vlmax);
                    } else {
                        vq0 = __riscv_vadd_vv_i32m1(vq0, v, vlmax);
                    }
                }

                for (int c = col_cut; c < block_w; c += (int)vlmax) {
                    const int rem = block_w - c;
                    const vbool32_t m = ((size_t)rem >= vlmax) ? mall
                                                               : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + c, vlmax);
                    v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
                    if (is_bottom) {
                        vq3 = __riscv_vadd_vv_i32m1(vq3, v, vlmax);
                    } else {
                        vq1 = __riscv_vadd_vv_i32m1(vq1, v, vlmax);
                    }
                }
            }

            int quad[4];
            quad[0] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vq0, vzero, vlmax));
            quad[1] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vq1, vzero, vlmax));
            quad[2] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vq2, vzero, vlmax));
            quad[3] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vq3, vzero, vlmax));

            const int sum = quad[0] + quad[1] + quad[2] + quad[3];
            if (sum != target_sum) {
                continue;
            }

            for (int i = 0; i < 3; ++i) {
                int max_idx = i;
                for (int j = i + 1; j < 4; ++j) {
                    if (quad[j] > quad[max_idx]) {
                        max_idx = j;
                    }
                }
                if (max_idx != i) {
                    int t = quad[i];
                    quad[i] = quad[max_idx];
                    quad[max_idx] = t;
                }
            }

            int duplicated = 0;
            for (int i = 0; i < count; ++i) {
                int same = 1;
                for (int k = 0; k < 4; ++k) {
                    if (signatures[i][k] != quad[k]) {
                        same = 0;
                        break;
                    }
                }
                if (same) {
                    duplicated = 1;
                    break;
                }
            }

            if (!duplicated) {
                for (int k = 0; k < 4; ++k) {
                    signatures[count][k] = quad[k];
                }
                ++count;
                if (count == max_signatures) {
                    return count;
                }
            }
        }
    }

    return count;
}
