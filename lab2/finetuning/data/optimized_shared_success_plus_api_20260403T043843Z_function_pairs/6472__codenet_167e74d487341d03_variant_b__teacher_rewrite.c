/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6472
 * Dataset record id: teacher::codenet_167e74d487341d03_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_167e74d487341d03_variant_b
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
int score_increasing_mask_neighbors(const int *matrix, int rows, int cols, int stride, int *row_scores) {
    if (!matrix || !row_scores || rows <= 0 || cols <= 0 || stride < cols || cols > 12) {
        return 0;
    }

    unsigned int mask_limit = 1u << cols;
    int total_score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * stride;
        int best_chain_sum = 0;
        int valid_mask_count = 0;

        for (unsigned int mask = 1; mask < mask_limit; ++mask) {
            int last_value = 0;
            int has_last = 0;
            int chain_sum = 0;
            int broken = 0;

            for (int c = 0; c < cols; ++c) {
                if (((mask >> c) & 1u) != 0u) {
                    int v = row[c];
                    if (!has_last || v > last_value) {
                        last_value = v;
                        has_last = 1;
                        chain_sum += v;
                    } else {
                        broken = 1;
                        break;
                    }
                }
            }

            if (broken) {
                continue;
            }

            ++valid_mask_count;
            if (chain_sum > best_chain_sum) {
                best_chain_sum = chain_sum;
            }
        }

        int neighborhood_balance = 0;
        if (r > 0 && r + 1 < rows && cols > 2) {
            for (int c = 1; c + 1 < cols; ++c) {
                int center = matrix[r * stride + c];
                int cross_sum = matrix[(r - 1) * stride + c] +
                                matrix[(r + 1) * stride + c] +
                                matrix[r * stride + (c - 1)] +
                                matrix[r * stride + (c + 1)];
                neighborhood_balance += center * 4 - cross_sum;
            }
        }

        row_scores[r] = best_chain_sum + valid_mask_count + neighborhood_balance;
        total_score += row_scores[r];
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_increasing_mask_neighbors(const int *matrix, int rows, int cols, int stride, int *row_scores)
{
    if (!matrix || !row_scores || rows <= 0 || cols <= 0 || stride < cols || cols > 12) {
        return 0;
    }

    int total_score = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * stride;

        int count_end[12];
        int best_end[12];
        int valid_mask_count = 0;
        int best_chain_sum = 0;

        for (int i = 0; i < cols; ++i) {
            int vi = row[i];
            int ci = 1;
            int bi = vi;

            for (int j = 0; j < i; ++j) {
                if (row[j] < vi) {
                    ci += count_end[j];
                    int cand = best_end[j] + vi;
                    if (cand > bi) {
                        bi = cand;
                    }
                }
            }

            count_end[i] = ci;
            best_end[i] = bi;
            valid_mask_count += ci;
            if (bi > best_chain_sum) {
                best_chain_sum = bi;
            }
        }

        int neighborhood_balance = 0;
        if (r > 0 && r + 1 < rows && cols > 2) {
            const int *row_up = matrix + (r - 1) * stride;
            const int *row_dn = matrix + (r + 1) * stride;

            int len = cols - 2;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int c = 1; c + 1 < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t vcenter = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + c, vl);
                vint32m1_t vdn = __riscv_vle32_v_i32m1(row_dn + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (c - 1), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row + (c + 1), vl);

                vint32m1_t vud = __riscv_vadd_vv_i32m1(vup, vdn, vl);
                vint32m1_t vlr = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                vint32m1_t vcross = __riscv_vadd_vv_i32m1(vud, vlr, vl);

                vint32m1_t vcenter2 = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);
                vint32m1_t vcenter4 = __riscv_vadd_vv_i32m1(vcenter2, vcenter2, vl);
                vint32m1_t vdiff32 = __riscv_vsub_vv_i32m1(vcenter4, vcross, vl);

                vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff32, 0, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, vdiff64, vl);

                c += (int)vl;
            }

            vint64m1_t init = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, init, vlmax);
            int64_t nb64 = 0;
            __riscv_vse64_v_i64m1(&nb64, red, 1);
            neighborhood_balance = (int)nb64;
        }

        row_scores[r] = best_chain_sum + valid_mask_count + neighborhood_balance;
        total_score += row_scores[r];
    }

    return total_score;
}
