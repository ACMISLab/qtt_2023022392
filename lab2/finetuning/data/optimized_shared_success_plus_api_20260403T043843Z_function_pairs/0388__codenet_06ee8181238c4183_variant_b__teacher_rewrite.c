/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0388
 * Dataset record id: teacher::codenet_06ee8181238c4183_variant_b::grounded_direct_v1
 * sample_id: codenet_06ee8181238c4183_variant_b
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
double min_region_neighbor_sum(const double *grid, int rows, int cols,
                               int row_start, int row_end,
                               int col_start, int col_end)
{
    double inside_sum = 0.0;
    double outside_sum = 0.0;
    int r, c, tmp;

    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (row_start > row_end) {
        tmp = row_start;
        row_start = row_end;
        row_end = tmp;
    }
    if (col_start > col_end) {
        tmp = col_start;
        col_start = col_end;
        col_end = tmp;
    }

    if (row_start < 0) row_start = 0;
    if (col_start < 0) col_start = 0;
    if (row_end > rows) row_end = rows;
    if (col_end > cols) col_end = cols;

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (c = 0; c < cols; ++c) {
            double local_sum = grid[row_base + c];

            if (r > 0) local_sum += grid[(r - 1) * cols + c];
            if (r + 1 < rows) local_sum += grid[(r + 1) * cols + c];
            if (c > 0) local_sum += grid[row_base + c - 1];
            if (c + 1 < cols) local_sum += grid[row_base + c + 1];

            if (r >= row_start && r < row_end && c >= col_start && c < col_end) {
                inside_sum += local_sum;
            } else {
                outside_sum += local_sum;
            }
        }
    }

    return inside_sum < outside_sum ? inside_sum : outside_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double min_region_neighbor_sum(const double *grid, int rows, int cols, int row_start, int row_end, int col_start, int col_end)
{
    double inside_sum = 0.0;
    double outside_sum = 0.0;
    int r, c, tmp;

    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (row_start > row_end) {
        tmp = row_start;
        row_start = row_end;
        row_end = tmp;
    }
    if (col_start > col_end) {
        tmp = col_start;
        col_start = col_end;
        col_end = tmp;
    }

    if (row_start < 0) row_start = 0;
    if (col_start < 0) col_start = 0;
    if (row_end > rows) row_end = rows;
    if (col_end > cols) col_end = cols;

    size_t vlmax64 = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc_in = __riscv_vfmv_v_f_f64m1(0.0, vlmax64);
    vfloat64m1_t vacc_out = __riscv_vfmv_v_f_f64m1(0.0, vlmax64);

    for (r = 0; r < rows; ++r) {
        const double *row_ptr = grid + (ptrdiff_t)r * (ptrdiff_t)cols;
        const double *up_ptr = (r > 0) ? (row_ptr - cols) : 0;
        const double *down_ptr = (r + 1 < rows) ? (row_ptr + cols) : 0;
        int row_in = (r >= row_start && r < row_end);

        if (cols == 1) {
            double local_sum = row_ptr[0];
            if (up_ptr) local_sum += up_ptr[0];
            if (down_ptr) local_sum += down_ptr[0];

            if (row_in && 0 >= col_start && 0 < col_end) {
                inside_sum += local_sum;
            } else {
                outside_sum += local_sum;
            }
            continue;
        }

        {
            double local_sum = row_ptr[0];
            if (up_ptr) local_sum += up_ptr[0];
            if (down_ptr) local_sum += down_ptr[0];
            local_sum += row_ptr[1];
            if (row_in && 0 >= col_start && 0 < col_end) {
                inside_sum += local_sum;
            } else {
                outside_sum += local_sum;
            }
        }

        if (cols > 2) {
            int vec_end = cols - 1;
            c = 1;
            while (c < vec_end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - c));

                vfloat64m1_t vcenter = __riscv_vle64_v_f64m1(row_ptr + c, vl);
                vfloat64m1_t vlocal = vcenter;

                if (up_ptr) {
                    vfloat64m1_t vup = __riscv_vle64_v_f64m1(up_ptr + c, vl);
                    vlocal = __riscv_vfadd_vv_f64m1(vlocal, vup, vl);
                }
                if (down_ptr) {
                    vfloat64m1_t vdn = __riscv_vle64_v_f64m1(down_ptr + c, vl);
                    vlocal = __riscv_vfadd_vv_f64m1(vlocal, vdn, vl);
                }

                vfloat64m1_t vleft = __riscv_vle64_v_f64m1(row_ptr + c - 1, vl);
                vfloat64m1_t vright = __riscv_vle64_v_f64m1(row_ptr + c + 1, vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, vleft, vl);
                vlocal = __riscv_vfadd_vv_f64m1(vlocal, vright, vl);

                if (row_in) {
                    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                    vuint64m1_t vcol = __riscv_vadd_vx_u64m1(vid, (uint64_t)c, vl);
                    vbool64_t m_ge = __riscv_vmsgeu_vx_u64m1_b64(vcol, (uint64_t)col_start, vl);
                    vbool64_t m_lt = __riscv_vmsltu_vx_u64m1_b64(vcol, (uint64_t)col_end, vl);
                    vbool64_t m_in = __riscv_vmand_mm_b64(m_ge, m_lt, vl);
                    vbool64_t m_out = __riscv_vmnot_m_b64(m_in, vl);

                    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
                    vfloat64m1_t v_in = __riscv_vmerge_vvm_f64m1(vzero, vlocal, m_in, vl);
                    vfloat64m1_t v_out = __riscv_vmerge_vvm_f64m1(vzero, vlocal, m_out, vl);
                    vacc_in = __riscv_vfadd_vv_f64m1(vacc_in, v_in, vl);
                    vacc_out = __riscv_vfadd_vv_f64m1(vacc_out, v_out, vl);
                } else {
                    vacc_out = __riscv_vfadd_vv_f64m1(vacc_out, vlocal, vl);
                }

                c += (int)vl;
            }
        }

        {
            int last = cols - 1;
            double local_sum = row_ptr[last];
            if (up_ptr) local_sum += up_ptr[last];
            if (down_ptr) local_sum += down_ptr[last];
            local_sum += row_ptr[last - 1];
            if (row_in && last >= col_start && last < col_end) {
                inside_sum += local_sum;
            } else {
                outside_sum += local_sum;
            }
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax64);
    vfloat64m1_t red_in = __riscv_vfredusum_vs_f64m1_f64m1(vacc_in, vzero, vlmax64);
    vfloat64m1_t red_out = __riscv_vfredusum_vs_f64m1_f64m1(vacc_out, vzero, vlmax64);
    double part_in, part_out;
    __riscv_vse64_v_f64m1(&part_in, red_in, 1);
    __riscv_vse64_v_f64m1(&part_out, red_out, 1);
    inside_sum += part_in;
    outside_sum += part_out;

    return inside_sum < outside_sum ? inside_sum : outside_sum;
}
