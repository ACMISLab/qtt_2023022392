/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2136
 * Dataset record id: teacher::codenet_4d5f0f139392fdb2_variant_b::grounded_direct_v1
 * sample_id: codenet_4d5f0f139392fdb2_variant_b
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
void sync_periodic_neighborhood(const int *src, int rows, int cols, int row_step, int col_step, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || row_step <= 0 || col_step <= 0) {
        return;
    }

    int lcm;
    if (row_step < col_step) {
        lcm = col_step;
        while (lcm % row_step) {
            lcm += col_step;
        }
    } else {
        lcm = row_step;
        while (lcm % col_step) {
            lcm += row_step;
        }
    }

    int block_h = row_step;
    int block_w = col_step;
    if (block_h > rows) block_h = rows;
    if (block_w > cols) block_w = cols;

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    int idx = r * cols + c;
                    int prev = 0;
                    int pr = r - row_step;
                    int pc = c - col_step;
                    if (pr >= 0 && pc >= 0) {
                        prev = src[pr * cols + pc];
                    }

                    if (((r + c) % lcm) < row_step) {
                        dst[idx] = sum + prev;
                    } else {
                        dst[idx] = sum - prev;
                    }

                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sync_periodic_neighborhood(const int *src, int rows, int cols, int row_step, int col_step, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || row_step <= 0 || col_step <= 0) {
        return;
    }

    int lcm;
    if (row_step < col_step) {
        lcm = col_step;
        while (lcm % row_step) {
            lcm += col_step;
        }
    } else {
        lcm = row_step;
        while (lcm % col_step) {
            lcm += row_step;
        }
    }

    int block_h = row_step;
    int block_w = col_step;
    if (block_h > rows) block_h = rows;
    if (block_w > cols) block_w = cols;

    int br = 0;
    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int r = br;
            while (r < r_end) {
                int c = bc;

                if (r > 0 && r < rows - 1) {
                    int pr = r - row_step;

                    int vbegin = c;
                    if (vbegin < 1) vbegin = 1;
                    if (pr >= 0 && vbegin < col_step) vbegin = col_step;
                    int vend = c_end;
                    if (vend > cols - 1) vend = cols - 1;

                    while (c < vbegin) {
                        int sum = 0;
                        int rr = r - 1;
                        while (rr <= r + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = c - 1;
                                while (cc <= c + 1) {
                                    if (cc >= 0 && cc < cols) {
                                        sum += src[rr * cols + cc];
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }

                        int prev = 0;
                        int pr = r - row_step;
                        int pc = c - col_step;
                        if (pr >= 0 && pc >= 0) {
                            prev = src[pr * cols + pc];
                        }

                        int idx = r * cols + c;
                        if (((r + c) % lcm) < row_step) {
                            dst[idx] = sum + prev;
                        } else {
                            dst[idx] = sum - prev;
                        }
                        c++;
                    }

                    const int *row_m1 = src + (r - 1) * cols;
                    const int *row_0 = src + r * cols;
                    const int *row_p1 = src + (r + 1) * cols;
                    int *dst_row = dst + r * cols;
                    const int *prev_row = (pr >= 0) ? (src + pr * cols) : 0;

                    while (c < vend) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vend - c));

                        vint32m1_t m1_l = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                        vint32m1_t m1_c = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                        vint32m1_t m1_r = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

                        vint32m1_t r0_l = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                        vint32m1_t r0_c = __riscv_vle32_v_i32m1(row_0 + c, vl);
                        vint32m1_t r0_r = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

                        vint32m1_t p1_l = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                        vint32m1_t p1_c = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                        vint32m1_t p1_r = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(m1_l, m1_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m1_r, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_l, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_r, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_l, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_r, vl);

                        vint32m1_t vprev;
                        if (prev_row) {
                            vprev = __riscv_vle32_v_i32m1(prev_row + (c - col_step), vl);
                        } else {
                            vprev = __riscv_vmv_v_x_i32m1(0, vl);
                        }

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t vrc = __riscv_vadd_vx_u32m1(vid, (uint32_t)(r + c), vl);
                        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vrc, (uint32_t)lcm, vl);
                        vbool32_t madd = __riscv_vmsltu_vx_u32m1_b32(vrem, (uint32_t)row_step, vl);

                        vint32m1_t vsub = __riscv_vsub_vv_i32m1(sumv, vprev, vl);
                        vint32m1_t vadd = __riscv_vadd_vv_i32m1(sumv, vprev, vl);
                        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vsub, vadd, madd, vl);
                        __riscv_vse32_v_i32m1(dst_row + c, vout, vl);

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    int prev = 0;
                    int pr = r - row_step;
                    int pc = c - col_step;
                    if (pr >= 0 && pc >= 0) {
                        prev = src[pr * cols + pc];
                    }

                    int idx = r * cols + c;
                    if (((r + c) % lcm) < row_step) {
                        dst[idx] = sum + prev;
                    } else {
                        dst[idx] = sum - prev;
                    }
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
