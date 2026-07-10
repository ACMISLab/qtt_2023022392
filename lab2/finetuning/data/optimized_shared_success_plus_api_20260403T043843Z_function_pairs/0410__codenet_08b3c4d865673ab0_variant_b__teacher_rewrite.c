/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0410
 * Dataset record id: teacher::codenet_08b3c4d865673ab0_variant_b::grounded_direct_v1
 * sample_id: codenet_08b3c4d865673ab0_variant_b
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
void neighborhood_digit_weight(const int *src, int rows, int cols, int *dst) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * cols + c] = 0;
            } else {
                int sum = 0;
                int dr = -1;
                while (dr <= 1) {
                    int dc = -1;
                    while (dc <= 1) {
                        int v = src[(r + dr) * cols + (c + dc)];
                        if (v < 0) {
                            v = -v;
                        }
                        int digits = 1;
                        while (v >= 10) {
                            v /= 10;
                            digits++;
                        }
                        sum += digits;
                        dc++;
                    }
                    dr++;
                }
                dst[r * cols + c] = sum;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_weight(const int *src, int rows, int cols, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (src == dst) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                    dst[r * cols + c] = 0;
                } else {
                    int sum = 0;
                    int dr = -1;
                    while (dr <= 1) {
                        int dc = -1;
                        while (dc <= 1) {
                            int v = src[(r + dr) * cols + (c + dc)];
                            if (v < 0) {
                                v = -v;
                            }
                            int digits = 1;
                            while (v >= 10) {
                                v /= 10;
                                digits++;
                            }
                            sum += digits;
                            dc++;
                        }
                        dr++;
                    }
                    dst[r * cols + c] = sum;
                }
                c++;
            }
            r++;
        }
        return;
    }

    int c0 = 0;
    while (c0 < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + c0, z, vl);
        c0 += (int)vl;
    }

    if (rows > 1) {
        int base = (rows - 1) * cols;
        int c1 = 0;
        while (c1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + base + c1, z, vl);
            c1 += (int)vl;
        }
    }

    if (rows <= 2) {
        return;
    }

    int r = 1;
    while (r < rows - 1) {
        int row_off = r * cols;
        dst[row_off] = 0;
        if (cols > 1) {
            dst[row_off + cols - 1] = 0;
        }
        r++;
    }

    if (cols <= 2) {
        return;
    }

    int top_buf[cols];
    int mid_buf[cols];
    int bot_buf[cols];
    int *top = top_buf;
    int *mid = mid_buf;
    int *bot = bot_buf;

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1(src + c, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vneg_v_i32m1_m(neg, v, vl);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        m = __riscv_vmsge_vx_i32m1_b32(v, 10, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 10000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 10000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

        __riscv_vse32_v_i32m1(top + c, digits, vl);
        c += (int)vl;
    }

    c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1(src + cols + c, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vneg_v_i32m1_m(neg, v, vl);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        m = __riscv_vmsge_vx_i32m1_b32(v, 10, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 10000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 10000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 100000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsge_vx_i32m1_b32(v, 1000000000, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

        __riscv_vse32_v_i32m1(mid + c, digits, vl);
        c += (int)vl;
    }

    r = 1;
    while (r < rows - 1) {
        int next_row_off = (r + 1) * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + next_row_off + c, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vneg_v_i32m1_m(neg, v, vl);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsge_vx_i32m1_b32(v, 10, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 100, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 1000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 10000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 100000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 1000000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 10000000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 100000000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsge_vx_i32m1_b32(v, 1000000000, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            __riscv_vse32_v_i32m1(bot + c, digits, vl);
            c += (int)vl;
        }

        int out_off = r * cols;
        int out_c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top + out_c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + out_c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + out_c + 1, vl);
            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + out_c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + out_c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + out_c + 1, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + out_c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + out_c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + out_c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            __riscv_vse32_v_i32m1(dst + out_off + out_c, sum, vl);

            out_c += (int)vl;
            remaining -= (int)vl;
        }

        int *tmp = top;
        top = mid;
        mid = bot;
        bot = tmp;
        r++;
    }
}
