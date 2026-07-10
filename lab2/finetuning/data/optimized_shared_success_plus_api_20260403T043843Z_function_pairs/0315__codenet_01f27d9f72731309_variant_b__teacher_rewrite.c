/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0315
 * Dataset record id: teacher::codenet_01f27d9f72731309_variant_b::grounded_direct_v1
 * sample_id: codenet_01f27d9f72731309_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int digit_window_score(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int total = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        const int *row_ptr = src + rr * cols;
                        long long v = row_ptr[cc];
                        if (v < 0) {
                            v = -v;
                        }

                        int digits = 1;
                        if (v != 0) {
                            digits = 0;
                            while (v != 0) {
                                digits++;
                                v /= 10;
                            }
                        }
                        sum += digits;
                    }
                    cc++;
                }
                rr++;
            }
            dst[r * cols + c] = sum;
            total += sum;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_window_score(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int prev_buf[cols];
    int cur_buf[cols];
    int next_buf[cols];
    int vert_buf[cols];
    int *prev = prev_buf;
    int *cur = cur_buf;
    int *next = next_buf;
    int *vert = vert_buf;

    int i = 0;
    while (i < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev + i, vzero, vl);
        i += (int)vl;
    }

    const int *row0 = src;
    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_in = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint64m2_t v_val64 = __riscv_vwadd_vx_i64m2(v_in, 0, vl);
            vint64m2_t v_sign = __riscv_vsra_vx_i64m2(v_val64, 63, vl);
            vint64m2_t v_mag = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(v_val64, v_sign, vl), v_sign, vl);

            vint32m1_t v_digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);

            __riscv_vse32_v_i32m1(cur + c, v_digits, vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *row1 = src + cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_in = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint64m2_t v_val64 = __riscv_vwadd_vx_i64m2(v_in, 0, vl);
            vint64m2_t v_sign = __riscv_vsra_vx_i64m2(v_val64, 63, vl);
            vint64m2_t v_mag = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(v_val64, v_sign, vl), v_sign, vl);

            vint32m1_t v_digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
            m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999999, vl);
            v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);

            __riscv_vse32_v_i32m1(next + c, v_digits, vl);
            c += (int)vl;
        }
    } else {
        int z = 0;
        while (z < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - z));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(next + z, vzero, vl);
            z += (int)vl;
        }
    }

    int total = 0;
    int row_total_arr[1];

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vp = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t vc = __riscv_vle32_v_i32m1(cur + c, vl);
            vint32m1_t vn = __riscv_vle32_v_i32m1(next + c, vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(vp, vc, vl);
            vs = __riscv_vadd_vv_i32m1(vs, vn, vl);
            __riscv_vse32_v_i32m1(vert + c, vs, vl);
            c += (int)vl;
        }

        int *dst_row = dst + r * cols;
        if (cols == 1) {
            dst_row[0] = vert[0];
        } else {
            dst_row[0] = vert[0] + vert[1];

            int cc = 1;
            while (cc <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - cc));
                vint32m1_t vlft = __riscv_vle32_v_i32m1(vert + cc - 1, vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(vert + cc, vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1(vert + cc + 1, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                __riscv_vse32_v_i32m1(dst_row + cc, vsum, vl);
                cc += (int)vl;
            }

            dst_row[cols - 1] = vert[cols - 2] + vert[cols - 1];
        }

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, 1);
        int tc = 0;
        while (tc < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - tc));
            vint32m1_t vrow = __riscv_vle32_v_i32m1(dst_row + tc, vl);
            vacc = __riscv_vredsum_vs_i32m1_i32m1(vrow, vacc, vl);
            tc += (int)vl;
        }
        __riscv_vse32_v_i32m1(row_total_arr, vacc, 1);
        total += row_total_arr[0];

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = cur;
            cur = next;
            next = tmp;

            int next_row = r + 2;
            if (next_row < rows) {
                const int *src_next = src + next_row * cols;
                int x = 0;
                while (x < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - x));
                    vint32m1_t v_in = __riscv_vle32_v_i32m1(src_next + x, vl);
                    vint64m2_t v_val64 = __riscv_vwadd_vx_i64m2(v_in, 0, vl);
                    vint64m2_t v_sign = __riscv_vsra_vx_i64m2(v_val64, 63, vl);
                    vint64m2_t v_mag = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(v_val64, v_sign, vl), v_sign, vl);

                    vint32m1_t v_digits = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999999, vl);
                    v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);

                    __riscv_vse32_v_i32m1(next + x, v_digits, vl);
                    x += (int)vl;
                }
            } else {
                int z = 0;
                while (z < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - z));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1(next + z, vzero, vl);
                    z += (int)vl;
                }
            }
        }
    }

    return total;
}
