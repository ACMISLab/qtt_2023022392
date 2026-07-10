/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2248
 * Dataset record id: teacher::codenet_51315a7c28ce1f2a_variant_b::grounded_direct_v1
 * sample_id: codenet_51315a7c28ce1f2a_variant_b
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
int compute_neighborhood_repeat_features(const int *matrix, int rows, int cols, int *neighbor_sum, int *has_repeat)
{
    if (!matrix || !neighbor_sum || !has_repeat || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int values[9];
            int n = 0;
            int sum = 0;
            int repeated = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = matrix[rr * cols + cc];
                    values[n++] = v;
                    sum += v;
                }
            }

            for (int i = 0; i < n; ++i) {
                int cur = values[i];
                for (int j = i + 1; j < n; ++j) {
                    if (cur == values[j]) {
                        repeated = 1;
                        goto write_out;
                    }
                }
            }

write_out:
            neighbor_sum[r * cols + c] = sum;
            has_repeat[r * cols + c] = repeated;
        }
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_neighborhood_repeat_features(const int *matrix, int rows, int cols, int *neighbor_sum, int *has_repeat)
{
    if (!matrix || !neighbor_sum || !has_repeat || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            int values[9];
            int n = 0;
            int sum = 0;
            int repeated = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = matrix[rr * cols + cc];
                    values[n++] = v;
                    sum += v;
                }
            }

            for (int i = 0; i < n; ++i) {
                int cur = values[i];
                for (int j = i + 1; j < n; ++j) {
                    if (cur == values[j]) {
                        repeated = 1;
                        goto write_boundary_out;
                    }
                }
            }

write_boundary_out:
            neighbor_sum[r * cols + c] = sum;
            has_repeat[r * cols + c] = repeated;
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            const int *row_up = matrix + (r - 1) * cols;
            const int *row_mid = matrix + r * cols;
            const int *row_dn = matrix + (r + 1) * cols;
            int *sum_out = neighbor_sum + r * cols;
            int *rep_out = has_repeat + r * cols;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
                vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
                vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
                vint32m1_t v5 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);
                vint32m1_t v6 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
                vint32m1_t v7 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                vint32m1_t v8 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

                acc = __riscv_vadd_vv_i32m1(acc, v0, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v1, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v2, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v3, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v4, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v5, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v6, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v7, vl);
                acc = __riscv_vadd_vv_i32m1(acc, v8, vl);

                __riscv_vse32_v_i32m1((int32_t *)(sum_out + c), acc, vl);
                vbool32_t mrep = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v2, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v3, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v4, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v5, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v0, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v2, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v3, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v4, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v5, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v1, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v3, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v4, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v5, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v2, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v3, v4, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v3, v5, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v3, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v3, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v3, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v4, v5, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v4, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v4, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v4, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v5, v6, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v5, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v5, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v6, v7, vl), vl);
                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v6, v8, vl), vl);

                mrep = __riscv_vmor_mm_b32(mrep, __riscv_vmseq_vv_i32m1_b32(v7, v8, vl), vl);

                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vrepeat = __riscv_vmerge_vxm_i32m1(vzero, 1, mrep, vl);
                __riscv_vse32_v_i32m1((int32_t *)(rep_out + c), vrepeat, vl);

                c += (int)vl;
            }
        }
    }

    return rows * cols;
}
