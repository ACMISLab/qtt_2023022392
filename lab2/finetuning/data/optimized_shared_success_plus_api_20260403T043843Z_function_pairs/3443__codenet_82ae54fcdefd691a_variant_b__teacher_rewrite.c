/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3443
 * Dataset record id: teacher::codenet_82ae54fcdefd691a_variant_b::grounded_direct_v1
 * sample_id: codenet_82ae54fcdefd691a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int update_region_from_queue_id(const int *queue_ids,
                                const int *row_index_for_id,
                                int queue_count,
                                int id,
                                const float *input,
                                float *output,
                                int rows,
                                int cols,
                                int radius)
{
    int ptr = 0;
    while (ptr < queue_count && queue_ids[ptr] != id) {
        ptr++;
    }

    if (queue_count == 0 || ptr == queue_count || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int center_row = row_index_for_id[ptr];
    if (center_row < 0) {
        center_row = 0;
    } else if (center_row >= rows) {
        center_row = rows - 1;
    }

    int row_begin = center_row - radius;
    int row_end = center_row + radius;
    if (row_begin < 0) {
        row_begin = 0;
    }
    if (row_end >= rows) {
        row_end = rows - 1;
    }

    int r = row_begin;
    while (r <= row_end) {
        int c = 0;
        while (c < cols) {
            float sum = 0.0f;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += input[rr * cols + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            output[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_region_from_queue_id(const int *queue_ids, const int *row_index_for_id, int queue_count, int id, const float *input, float *output, int rows, int cols, int radius)
{
    int ptr = 0;
    while (ptr < queue_count && queue_ids[ptr] != id) {
        ptr++;
    }

    if (queue_count == 0 || ptr == queue_count || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int center_row = row_index_for_id[ptr];
    if (center_row < 0) {
        center_row = 0;
    } else if (center_row >= rows) {
        center_row = rows - 1;
    }

    int row_begin = center_row - radius;
    int row_end = center_row + radius;
    if (row_begin < 0) {
        row_begin = 0;
    }
    if (row_end >= rows) {
        row_end = rows - 1;
    }

    for (int r = row_begin; r <= row_end; r++) {
        float *out_row = output + (int64_t)r * cols;
        const float *in_row0 = input + (int64_t)r * cols;
        const float *in_rowm1 = (r > 0) ? (in_row0 - cols) : (const float *)0;
        const float *in_rowp1 = (r + 1 < rows) ? (in_row0 + cols) : (const float *)0;

        if (cols >= 3) {
            int c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                if (in_rowm1) {
                    const float *in_ptr = in_rowm1 + c;
                    vfloat32m1_t vlft = __riscv_vle32_v_f32m1(in_ptr - 1, vl);
                    vfloat32m1_t vmid = __riscv_vle32_v_f32m1(in_ptr, vl);
                    vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(in_ptr + 1, vl);
                    vfloat32m1_t row_sum = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                    row_sum = __riscv_vfadd_vv_f32m1(row_sum, vrgt, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, row_sum, vl);
                }

                {
                    const float *in_ptr = in_row0 + c;
                    vfloat32m1_t vlft = __riscv_vle32_v_f32m1(in_ptr - 1, vl);
                    vfloat32m1_t vmid = __riscv_vle32_v_f32m1(in_ptr, vl);
                    vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(in_ptr + 1, vl);
                    vfloat32m1_t row_sum = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                    row_sum = __riscv_vfadd_vv_f32m1(row_sum, vrgt, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, row_sum, vl);
                }

                if (in_rowp1) {
                    const float *in_ptr = in_rowp1 + c;
                    vfloat32m1_t vlft = __riscv_vle32_v_f32m1(in_ptr - 1, vl);
                    vfloat32m1_t vmid = __riscv_vle32_v_f32m1(in_ptr, vl);
                    vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(in_ptr + 1, vl);
                    vfloat32m1_t row_sum = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                    row_sum = __riscv_vfadd_vv_f32m1(row_sum, vrgt, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, row_sum, vl);
                }

                __riscv_vse32_v_f32m1(out_row + c, acc, vl);
                c += (int)vl;
            }

            {
                float sum0 = 0.0f;
                if (in_rowm1) {
                    sum0 += in_rowm1[0] + in_rowm1[1];
                }
                sum0 += in_row0[0] + in_row0[1];
                if (in_rowp1) {
                    sum0 += in_rowp1[0] + in_rowp1[1];
                }
                out_row[0] = sum0;
            }

            {
                int c1 = cols - 1;
                float sum1 = 0.0f;
                if (in_rowm1) {
                    sum1 += in_rowm1[c1 - 1] + in_rowm1[c1];
                }
                sum1 += in_row0[c1 - 1] + in_row0[c1];
                if (in_rowp1) {
                    sum1 += in_rowp1[c1 - 1] + in_rowp1[c1];
                }
                out_row[c1] = sum1;
            }
        } else {
            for (int c = 0; c < cols; c++) {
                float sum = 0.0f;
                for (int rr = r - 1; rr <= r + 1; rr++) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; cc++) {
                            if (cc >= 0 && cc < cols) {
                                sum += input[(int64_t)rr * cols + cc];
                            }
                        }
                    }
                }
                out_row[c] = sum;
            }
        }
    }

    return 1;
}
