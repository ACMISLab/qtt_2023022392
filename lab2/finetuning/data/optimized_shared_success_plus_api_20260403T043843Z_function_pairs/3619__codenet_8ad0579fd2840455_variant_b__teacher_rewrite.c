/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3619
 * Dataset record id: teacher::codenet_8ad0579fd2840455_variant_b::grounded_direct_v1
 * sample_id: codenet_8ad0579fd2840455_variant_b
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
int partitioned_block_neighborhood_accum(int *matrix, int rows, int cols, int block_cols, int pivot, long *row_scores)
{
    if (matrix == 0 || row_scores == 0 || rows <= 0 || cols <= 0 || block_cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        long accum = 0;
        int block_start = 0;

        while (block_start < cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            int i = block_start;
            int j = block_end;

            while (1) {
                while (i < block_end && matrix[r * cols + i] < pivot) {
                    i++;
                }

                do {
                    j--;
                } while (j >= block_start && matrix[r * cols + j] > pivot);

                if (i >= j) {
                    break;
                }

                int tmp = matrix[r * cols + i];
                matrix[r * cols + i] = matrix[r * cols + j];
                matrix[r * cols + j] = tmp;
                i++;
            }

            int c = block_start;
            while (c < block_end) {
                int center = matrix[r * cols + c];
                int left = (c > block_start) ? matrix[r * cols + (c - 1)] : center;
                int right = (c + 1 < block_end) ? matrix[r * cols + (c + 1)] : center;
                accum += (long)(left + center + right);
                c++;
            }

            block_start = block_end;
        }

        row_scores[r] = accum;
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partitioned_block_neighborhood_accum(int *matrix, int rows, int cols, int block_cols, int pivot, long *row_scores)
{
    if (matrix == 0 || row_scores == 0 || rows <= 0 || cols <= 0 || block_cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        long accum = 0;
        int *row_ptr = matrix + r * cols;
        int block_start = 0;

        while (block_start < cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            int i = block_start;
            int j = block_end;
            while (1) {
                while (i < block_end && row_ptr[i] < pivot) {
                    ++i;
                }

                do {
                    --j;
                } while (j >= block_start && row_ptr[j] > pivot);

                if (i >= j) {
                    break;
                }

                int tmp = row_ptr[i];
                row_ptr[i] = row_ptr[j];
                row_ptr[j] = tmp;
                ++i;
            }

            if (block_start < block_end) {
                int first_center = row_ptr[block_start];
                int first_right = (block_start + 1 < block_end) ? row_ptr[block_start + 1] : first_center;
                accum += (long)(first_center + first_center + first_right);

                if (block_start + 1 < block_end) {
                    int last_idx = block_end - 1;
                    int idx = block_start + 1;
                    int interior_end = last_idx;

                    if (idx < interior_end) {
                        const int interior_count = interior_end - idx;
                        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_count);
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                        while (idx < interior_end) {
                            unsigned int remaining = (unsigned int)(interior_end - idx);
                            unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
                            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

                            vint32m1_t vleft = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + idx - 1), vlmax);
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + idx), vlmax);
                            vint32m1_t vright = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + idx + 1), vlmax);
                            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vcenter, vlmax);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vlmax);

                            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vsum, vlmax);
                            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vlmax);
                            idx += (int)vlmax;
                        }

                        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
                        int64_t partial = 0;
                        __riscv_vse64_v_i64m1(&partial, vred, 1);
                        accum += (long)partial;
                    }

                    int last_center = row_ptr[last_idx];
                    int last_left = row_ptr[last_idx - 1];
                    accum += (long)(last_left + last_center + last_center);
                }
            }

            block_start = block_end;
        }

        row_scores[r] = accum;
    }

    return 0;
}
