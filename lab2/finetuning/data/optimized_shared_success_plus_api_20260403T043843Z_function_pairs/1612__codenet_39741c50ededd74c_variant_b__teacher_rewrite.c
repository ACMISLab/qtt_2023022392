/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1612
 * Dataset record id: teacher::codenet_39741c50ededd74c_variant_b::grounded_direct_v1
 * sample_id: codenet_39741c50ededd74c_variant_b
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
int diagonal_neighborhood_accumulate(int rows, int cols,
                                     const int input[rows][cols],
                                     int start_diag, int diag_limit,
                                     int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_diag = rows + cols - 1;
    if (start_diag < 0) {
        start_diag = 0;
    }
    if (diag_limit > max_diag) {
        diag_limit = max_diag;
    }
    if (start_diag >= diag_limit) {
        return 0;
    }

    int checksum = 0;

    for (int d = start_diag; d < diag_limit; ++d) {
        int r_begin = d - (cols - 1);
        if (r_begin < 0) {
            r_begin = 0;
        }

        int r_end = d;
        if (r_end >= rows) {
            r_end = rows - 1;
        }

        for (int r = r_begin; r <= r_end; ++r) {
            int c = d - r;
            int local_sum = 0;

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
                    local_sum += input[rr][cc];
                }
            }

            output[r][c] = local_sum;
            checksum += (d & 1) ? (local_sum * 2) : local_sum;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diagonal_neighborhood_accumulate(int rows, int cols, const int input[rows][cols], int start_diag, int diag_limit, int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_diag = rows + cols - 1;
    if (start_diag < 0) {
        start_diag = 0;
    }
    if (diag_limit > max_diag) {
        diag_limit = max_diag;
    }
    if (start_diag >= diag_limit) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        int checksum = 0;
        for (int d = start_diag; d < diag_limit; ++d) {
            int r_begin = d - (cols - 1);
            if (r_begin < 0) {
                r_begin = 0;
            }

            int r_end = d;
            if (r_end >= rows) {
                r_end = rows - 1;
            }

            for (int r = r_begin; r <= r_end; ++r) {
                int c = d - r;
                int local_sum = 0;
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
                        local_sum += input[rr][cc];
                    }
                }
                output[r][c] = local_sum;
                checksum += (d & 1) ? (local_sum * 2) : local_sum;
            }
        }
        return checksum;
    }

    const int *in_base = &input[0][0];
    int *out_base = &output[0][0];
    const ptrdiff_t diag_stride = (ptrdiff_t)(cols - 1) * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)((rows < cols) ? rows : cols));
    const int step = (int)vl;
    vint32m1_t v_chk = __riscv_vmv_v_x_i32m1(0, vl);
    int chk_tail = 0;

    for (int d = start_diag; d < diag_limit; ++d) {
        int r_begin = d - (cols - 1);
        if (r_begin < 0) {
            r_begin = 0;
        }

        int r_end = d;
        if (r_end >= rows) {
            r_end = rows - 1;
        }

        int r_int_begin = r_begin;
        if (r_int_begin < 1) {
            r_int_begin = 1;
        }
        int t = d - (cols - 2);
        if (r_int_begin < t) {
            r_int_begin = t;
        }

        int r_int_end = r_end;
        if (r_int_end > rows - 2) {
            r_int_end = rows - 2;
        }
        t = d - 1;
        if (r_int_end > t) {
            r_int_end = t;
        }

        for (int r = r_begin; r < r_int_begin; ++r) {
            int c = d - r;
            int local_sum = 0;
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
                    local_sum += input[rr][cc];
                }
            }
            output[r][c] = local_sum;
            chk_tail += (d & 1) ? (local_sum * 2) : local_sum;
        }

        int r = r_int_begin;
        if (r_int_begin <= r_int_end && step > 0) {
            for (; r + step - 1 <= r_int_end; r += step) {
                int c0 = d - r;
                ptrdiff_t idx0 = (ptrdiff_t)r * (ptrdiff_t)cols + (ptrdiff_t)c0;

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 - cols - 1, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 - cols, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 - cols + 1, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 - 1, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 + 1, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 + cols - 1, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 + cols, diag_stride, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vlse32_v_i32m1(in_base + idx0 + cols + 1, diag_stride, vl), vl);

                __riscv_vsse32_v_i32m1(out_base + idx0, diag_stride, vsum, vl);

                if (d & 1) {
                    vint32m1_t v2 = __riscv_vadd_vv_i32m1(vsum, vsum, vl);
                    v_chk = __riscv_vadd_vv_i32m1(v_chk, v2, vl);
                } else {
                    v_chk = __riscv_vadd_vv_i32m1(v_chk, vsum, vl);
                }
            }
        }

        for (; r <= r_int_end; ++r) {
            int c = d - r;
            int local_sum = 0;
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
                    local_sum += input[rr][cc];
                }
            }
            output[r][c] = local_sum;
            chk_tail += (d & 1) ? (local_sum * 2) : local_sum;
        }

        int r_suf = (r_int_end + 1 > r_begin) ? (r_int_end + 1) : r_begin;
        if (r_suf < r_int_begin) {
            r_suf = r_int_begin;
        }
        for (int rr = r_suf; rr <= r_end; ++rr) {
            int c = d - rr;
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rrr = rr + dr;
                if (rrr < 0 || rrr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += input[rrr][cc];
                }
            }
            output[rr][c] = local_sum;
            chk_tail += (d & 1) ? (local_sum * 2) : local_sum;
        }
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_chk, v_zero, vl);
    return __riscv_vmv_x_s_i32m1_i32(v_red) + chk_tail;
}
