/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3625
 * Dataset record id: teacher::codenet_8b1441c2f40c79df_variant_b::grounded_direct_v1
 * sample_id: codenet_8b1441c2f40c79df_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int build_frontier_blend_matrix(
    const int *banks,
    int bank_count,
    int rows,
    int cols,
    int *front_rows,
    int *output
) {
    if (!banks || !front_rows || !output || bank_count <= 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int produced_rows = 0;

    for (int out_r = 0; out_r < rows; ++out_r) {
        int chosen_bank = -1;
        long long chosen_sum = 0;

        for (int b = 0; b < bank_count; ++b) {
            int src_r = front_rows[b];
            if (src_r < 0 || src_r >= rows) {
                continue;
            }

            int base = (b * rows + src_r) * cols;
            long long row_sum = 0;
            for (int c = 0; c < cols; ++c) {
                row_sum += banks[base + c];
            }

            if (chosen_bank < 0 || row_sum < chosen_sum) {
                chosen_bank = b;
                chosen_sum = row_sum;
            }
        }

        if (chosen_bank < 0) {
            break;
        }

        int src_r = front_rows[chosen_bank];
        int src_base = (chosen_bank * rows + src_r) * cols;

        for (int c = 0; c < cols; ++c) {
            long long acc = banks[src_base + c];
            int count = 1;

            if (c > 0) {
                acc += banks[src_base + c - 1];
                ++count;
            }
            if (c + 1 < cols) {
                acc += banks[src_base + c + 1];
                ++count;
            }
            if (src_r > 0) {
                acc += banks[(chosen_bank * rows + (src_r - 1)) * cols + c];
                ++count;
            }
            if (src_r + 1 < rows) {
                acc += banks[(chosen_bank * rows + (src_r + 1)) * cols + c];
                ++count;
            }

            output[produced_rows * cols + c] = (int)(acc / count);
        }

        front_rows[chosen_bank] = src_r - 1;
        ++produced_rows;
    }

    return produced_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_frontier_blend_matrix(const int *banks, int bank_count, int rows, int cols, int *front_rows, int *output)
{
    if (!banks || !front_rows || !output || bank_count <= 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int produced_rows = 0;

    for (int out_r = 0; out_r < rows; ++out_r) {
        int chosen_bank = -1;
        long long chosen_sum = 0;

        for (int b = 0; b < bank_count; ++b) {
            int src_r = front_rows[b];
            if (src_r < 0 || src_r >= rows) {
                continue;
            }

            int base = (b * rows + src_r) * cols;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
            vint64m2_t v_row_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(banks + base + c), vl);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                vint64m2_t v_wide = __riscv_vwadd_vv_i64m2(v, v0, vl);
                v_row_acc = __riscv_vadd_vv_i64m2(v_row_acc, v_wide, vl);
                c += (int)vl;
            }
            vint64m1_t v_sum0 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_row_acc, v_sum0, vlmax);
            long long row_sum = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

            if (chosen_bank < 0 || row_sum < chosen_sum) {
                chosen_bank = b;
                chosen_sum = row_sum;
            }
        }

        if (chosen_bank < 0) {
            break;
        }

        int src_r = front_rows[chosen_bank];
        int src_base = (chosen_bank * rows + src_r) * cols;
        int out_base = produced_rows * cols;

        {
            int c0 = 0;
            long long acc0 = banks[src_base + c0];
            int count0 = 1;
            if (c0 + 1 < cols) {
                acc0 += banks[src_base + c0 + 1];
                ++count0;
            }
            if (src_r > 0) {
                acc0 += banks[(chosen_bank * rows + (src_r - 1)) * cols + c0];
                ++count0;
            }
            if (src_r + 1 < rows) {
                acc0 += banks[(chosen_bank * rows + (src_r + 1)) * cols + c0];
                ++count0;
            }
            output[out_base + c0] = (int)(acc0 / count0);
        }

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;
            int up_base = (chosen_bank * rows + (src_r - 1)) * cols;
            int down_base = (chosen_bank * rows + (src_r + 1)) * cols;
            int has_up = (src_r > 0);
            int has_down = (src_r + 1 < rows);

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(banks + src_base + c), vl);
                vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(banks + src_base + c - 1), vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(banks + src_base + c + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                int count = 3;

                if (has_up) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(banks + up_base + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    ++count;
                }
                if (has_down) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(banks + down_base + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    ++count;
                }

                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, count, vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + out_base + c), vout, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c1 = cols - 1;
            long long acc1 = banks[src_base + c1];
            int count1 = 1;
            if (c1 > 0) {
                acc1 += banks[src_base + c1 - 1];
                ++count1;
            }
            if (src_r > 0) {
                acc1 += banks[(chosen_bank * rows + (src_r - 1)) * cols + c1];
                ++count1;
            }
            if (src_r + 1 < rows) {
                acc1 += banks[(chosen_bank * rows + (src_r + 1)) * cols + c1];
                ++count1;
            }
            output[out_base + c1] = (int)(acc1 / count1);
        }

        front_rows[chosen_bank] = src_r - 1;
        ++produced_rows;
    }

    return produced_rows;
}
