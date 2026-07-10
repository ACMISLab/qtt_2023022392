/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0296
 * Dataset record id: teacher::codenet_0097a16ba9dfd025_variant_b::grounded_direct_v1
 * sample_id: codenet_0097a16ba9dfd025_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_block_neighbor_contrast(const int *mat, int rows, int cols, int block_h, int block_w, int *out_scores) {
    if (!mat || !out_scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int out_idx = 0;

    for (int r0 = 0; r0 < rows; r0 += block_h) {
        for (int c0 = 0; c0 < cols; c0 += block_w) {
            int r_end = r0 + block_h;
            int c_end = c0 + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            int block_count = 0;

            for (int r = r0; r < r_end; ++r) {
                for (int c = c0; c < c_end; ++c) {
                    int v = mat[r * cols + c];

                    int nr_begin = (r > 0) ? (r - 1) : r;
                    int nr_end = (r + 1 < rows) ? (r + 1) : r;
                    int nc_begin = (c > 0) ? (c - 1) : c;
                    int nc_end = (c + 1 < cols) ? (c + 1) : c;

                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int nr = nr_begin; nr <= nr_end; ++nr) {
                        for (int nc = nc_begin; nc <= nc_end; ++nc) {
                            if (nr == r && nc == c) {
                                continue;
                            }
                            neighbor_sum += mat[nr * cols + nc];
                            neighbor_count++;
                        }
                    }

                    if (neighbor_count > 0) {
                        int avg = neighbor_sum / neighbor_count;
                        int diff = v - avg;
                        if (diff < 0) diff = -diff;
                        block_sum += diff;
                        block_count++;
                    }
                }
            }

            out_scores[out_idx++] = (block_count > 0) ? (block_sum / block_count) : 0;
        }
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_neighbor_contrast(const int *mat, int rows, int cols, int block_h, int block_w, int *out_scores)
{
    if (!mat || !out_scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int out_idx = 0;

    for (int r0 = 0; r0 < rows; r0 += block_h) {
        for (int c0 = 0; c0 < cols; c0 += block_w) {
            int r_end = r0 + block_h;
            int c_end = c0 + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            int block_count = 0;

            for (int r = r0; r < r_end; ++r) {
                int c = c0;

                while (c < c_end) {
                    if (r > 0 && (r + 1) < rows && c > 0) {
                        int vec_end = c_end;
                        if (vec_end > cols - 1) vec_end = cols - 1;

                        if (c < vec_end) {
                            int chunk = vec_end - c;
                            if (chunk > 256) chunk = 256;

                            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

                            const int *row_up = mat + (r - 1) * cols;
                            const int *row_mid = mat + r * cols;
                            const int *row_dn = mat + (r + 1) * cols;

                            vint32m1_t neighbor_sum_v = __riscv_vmv_v_x_i32m1(0, vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_up + c - 1, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_up + c, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_up + c + 1, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_mid + c - 1, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_mid + c + 1, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_dn + c - 1, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_dn + c, vl), vl);
                            neighbor_sum_v = __riscv_vadd_vv_i32m1(neighbor_sum_v, __riscv_vle32_v_i32m1(row_dn + c + 1, vl), vl);

                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_mid + c, vl);
                            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(neighbor_sum_v, 8, vl);
                            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcenter, vavg, vl);
                            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                            vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
                            vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, neg, vl);

                            vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vacc0, vl);
                            int partial = 0;
                            __riscv_vse32_v_i32m1(&partial, vred, 1);
                            block_sum += partial;

                            block_count += (int)vl;
                            c += (int)vl;
                            continue;
                        }
                    }

                    int v = mat[r * cols + c];

                    int nr_begin = (r > 0) ? (r - 1) : r;
                    int nr_end2 = (r + 1 < rows) ? (r + 1) : r;
                    int nc_begin = (c > 0) ? (c - 1) : c;
                    int nc_end2 = (c + 1 < cols) ? (c + 1) : c;

                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int nr = nr_begin; nr <= nr_end2; ++nr) {
                        for (int nc = nc_begin; nc <= nc_end2; ++nc) {
                            if (nr == r && nc == c) {
                                continue;
                            }
                            neighbor_sum += mat[nr * cols + nc];
                            neighbor_count++;
                        }
                    }

                    if (neighbor_count > 0) {
                        int avg = neighbor_sum / neighbor_count;
                        int diff = v - avg;
                        if (diff < 0) diff = -diff;
                        block_sum += diff;
                        block_count++;
                    }

                    ++c;
                }
            }

            out_scores[out_idx++] = (block_count > 0) ? (block_sum / block_count) : 0;
        }
    }

    return out_idx;
}
