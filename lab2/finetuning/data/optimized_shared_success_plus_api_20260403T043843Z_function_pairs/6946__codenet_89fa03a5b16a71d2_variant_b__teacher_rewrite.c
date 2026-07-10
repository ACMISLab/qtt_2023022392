/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6946
 * Dataset record id: teacher::codenet_89fa03a5b16a71d2_variant_b::grounded_direct_v1
 * sample_id: codenet_89fa03a5b16a71d2_variant_b
 * split: val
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
void neighborhood_block_reduce(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    int out_cols = (cols + block_cols - 1) / block_cols;
    int out_r = 0;

    for (int br = 0; br < rows; br += block_rows, ++out_r) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int out_c = 0;
        for (int bc = 0; bc < cols; bc += block_cols, ++out_c) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int local_sum = 0;
                    int nr_start = (r > 0) ? (r - 1) : r;
                    int nr_end = (r + 1 < rows) ? (r + 1) : r;
                    int nc_start = (c > 0) ? (c - 1) : c;
                    int nc_end = (c + 1 < cols) ? (c + 1) : c;

                    for (int nr = nr_start; nr <= nr_end; ++nr) {
                        int row_base = nr * cols;
                        for (int nc = nc_start; nc <= nc_end; ++nc) {
                            local_sum += src[row_base + nc];
                        }
                    }

                    block_sum += local_sum;
                }
            }

            dst[out_r * out_cols + out_c] = block_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_reduce(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    const int out_cols = (cols + block_cols - 1) / block_cols;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int br = 0, out_r = 0; br < rows; br += block_rows, ++out_r) {
        int r_end = br + block_rows;
        if (r_end > rows) r_end = rows;

        for (int bc = 0, out_c = 0; bc < cols; bc += block_cols, ++out_c) {
            int c_end = bc + block_cols;
            if (c_end > cols) c_end = cols;

            int block_sum_scalar = 0;
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int interior_start = bc;
            if (interior_start < 1) interior_start = 1;
            int interior_end = c_end;
            if (interior_end > cols - 1) interior_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                const int nr_start = (r > 0) ? (r - 1) : r;
                const int nr_end = (r + 1 < rows) ? (r + 1) : r;

                for (int c = bc; c < c_end && c < interior_start; ++c) {
                    int local_sum = 0;
                    const int nc_start = (c > 0) ? (c - 1) : c;
                    const int nc_end = (c + 1 < cols) ? (c + 1) : c;
                    for (int nr = nr_start; nr <= nr_end; ++nr) {
                        const int32_t *rowp = (const int32_t *)(src + nr * cols);
                        for (int nc = nc_start; nc <= nc_end; ++nc) {
                            local_sum += (int)rowp[nc];
                        }
                    }
                    block_sum_scalar += local_sum;
                }
                for (int c = interior_end; c < c_end; ++c) {
                    int local_sum = 0;
                    const int nc_start = (c > 0) ? (c - 1) : c;
                    const int nc_end = (c + 1 < cols) ? (c + 1) : c;
                    for (int nr = nr_start; nr <= nr_end; ++nr) {
                        const int32_t *rowp = (const int32_t *)(src + nr * cols);
                        for (int nc = nc_start; nc <= nc_end; ++nc) {
                            local_sum += (int)rowp[nc];
                        }
                    }
                    block_sum_scalar += local_sum;
                }

                const int interior_len = interior_end - interior_start;
                if (interior_len > 0) {
                    for (int nr = nr_start; nr <= nr_end; ++nr) {
                        const int32_t *rowp = (const int32_t *)(src + nr * cols + interior_start);
                        int off = 0;
                        while (off < interior_len) {
                            const int rem = interior_len - off;
                            const size_t vl = (rem >= (int)vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)rem);

                            const int32_t *base = rowp + off;
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                            vint32m1_t vcen = __riscv_vle32_v_i32m1(base, vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);
                            vint32m1_t vhsum = __riscv_vadd_vv_i32m1(vleft, vcen, vl);
                            vhsum = __riscv_vadd_vv_i32m1(vhsum, vright, vl);

                            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vhsum, vl);
                            off += (int)vl;
                        }
                    }
                }
            }

            int block_sum_vec = 0;
            {
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vz, vlmax);
                __riscv_vse32_v_i32m1((int32_t *)&block_sum_vec, vred, 1);
            }

            dst[out_r * out_cols + out_c] = block_sum_scalar + block_sum_vec;
        }
    }
}
