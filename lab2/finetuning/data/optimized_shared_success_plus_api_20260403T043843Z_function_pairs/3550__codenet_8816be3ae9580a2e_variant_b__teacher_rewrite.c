/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3550
 * Dataset record id: teacher::codenet_8816be3ae9580a2e_variant_b::grounded_direct_v1
 * sample_id: codenet_8816be3ae9580a2e_variant_b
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
int smooth_blocked_matrix(int rows, int cols, const int in[rows][cols], int out[rows][cols], int a, int b)
{
    if (rows <= 0 || cols <= 0 || a <= 0 || b <= 0) {
        return 0;
    }

    int block = a;
    while (block % b != 0) {
        if (block > 2147483647 - a) {
            block = b;
            break;
        }
        block += a;
    }

    if (block < 1) {
        block = 1;
    }
    if (block > rows) {
        block = rows;
    }
    if (block > cols) {
        block = cols;
    }

    int total = 0;
    int r0 = 0;
    while (r0 < rows) {
        int c0 = 0;
        int r_end = r0 + block;
        if (r_end > rows) {
            r_end = rows;
        }

        while (c0 < cols) {
            int c_end = c0 + block;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = r0;
            while (r < r_end) {
                int c = c0;
                while (c < c_end) {
                    int sum = in[r][c];
                    int cnt = 1;

                    if (r > r0) {
                        sum += in[r - 1][c];
                        cnt++;
                    }
                    if (r + 1 < r_end) {
                        sum += in[r + 1][c];
                        cnt++;
                    }
                    if (c > c0) {
                        sum += in[r][c - 1];
                        cnt++;
                    }
                    if (c + 1 < c_end) {
                        sum += in[r][c + 1];
                        cnt++;
                    }

                    out[r][c] = sum / cnt;
                    total += out[r][c];
                    c++;
                }
                r++;
            }

            c0 += block;
        }

        r0 += block;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_blocked_matrix(int rows, int cols, const int in[rows][cols], int out[rows][cols], int a, int b)
{
    if (rows <= 0 || cols <= 0 || a <= 0 || b <= 0) {
        return 0;
    }

    int block = a;
    while (block % b != 0) {
        if (block > 2147483647 - a) {
            block = b;
            break;
        }
        block += a;
    }

    if (block < 1) {
        block = 1;
    }
    if (block > rows) {
        block = rows;
    }
    if (block > cols) {
        block = cols;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    int total = 0;
    int r0 = 0;
    while (r0 < rows) {
        int c0 = 0;
        int r_end = r0 + block;
        if (r_end > rows) {
            r_end = rows;
        }

        while (c0 < cols) {
            int c_end = c0 + block;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = r0;
            while (r < r_end) {
                if (r > r0 && r + 1 < r_end && c_end - c0 >= 3) {
                    int c = c0;

                    {
                        int sum = in[r][c];
                        int cnt = 1;
                        sum += in[r - 1][c];
                        cnt++;
                        sum += in[r + 1][c];
                        cnt++;
                        if (c + 1 < c_end) {
                            sum += in[r][c + 1];
                            cnt++;
                        }
                        out[r][c] = sum / cnt;
                        total += out[r][c];
                        c++;
                    }

                    const int vec_end = c_end - 1;
                    const vint32m1_t vfive = __riscv_vmv_v_x_i32m1(5, vlmax);
                    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

                    while (c + (int)vlmax <= vec_end) {
                        const vint32m1_t v_center = __riscv_vle32_v_i32m1(&in[r][c], vlmax);
                        const vint32m1_t v_up = __riscv_vle32_v_i32m1(&in[r - 1][c], vlmax);
                        const vint32m1_t v_down = __riscv_vle32_v_i32m1(&in[r + 1][c], vlmax);
                        const vint32m1_t v_left = __riscv_vle32_v_i32m1(&in[r][c - 1], vlmax);
                        const vint32m1_t v_right = __riscv_vle32_v_i32m1(&in[r][c + 1], vlmax);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vlmax);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vlmax);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vlmax);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vlmax);

                        const vint32m1_t v_out = __riscv_vdiv_vv_i32m1(v_sum, vfive, vlmax);
                        __riscv_vse32_v_i32m1(&out[r][c], v_out, vlmax);
                        vtot = __riscv_vadd_vv_i32m1(vtot, v_out, vlmax);

                        c += (int)vlmax;
                    }

                    if (c != c0 + 1) {
                        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtot, vzero, vlmax);
                        total += (int)__riscv_vmv_x_s_i32m1_i32(vred);
                    }

                    while (c < vec_end) {
                        const int sum = in[r][c] + in[r - 1][c] + in[r + 1][c] + in[r][c - 1] + in[r][c + 1];
                        const int v = sum / 5;
                        out[r][c] = v;
                        total += v;
                        c++;
                    }

                    {
                        int c_last = c_end - 1;
                        int sum = in[r][c_last];
                        int cnt = 1;
                        sum += in[r - 1][c_last];
                        cnt++;
                        sum += in[r + 1][c_last];
                        cnt++;
                        if (c_last > c0) {
                            sum += in[r][c_last - 1];
                            cnt++;
                        }
                        out[r][c_last] = sum / cnt;
                        total += out[r][c_last];
                    }
                } else {
                    int c = c0;
                    while (c < c_end) {
                        int sum = in[r][c];
                        int cnt = 1;

                        if (r > r0) {
                            sum += in[r - 1][c];
                            cnt++;
                        }
                        if (r + 1 < r_end) {
                            sum += in[r + 1][c];
                            cnt++;
                        }
                        if (c > c0) {
                            sum += in[r][c - 1];
                            cnt++;
                        }
                        if (c + 1 < c_end) {
                            sum += in[r][c + 1];
                            cnt++;
                        }

                        out[r][c] = sum / cnt;
                        total += out[r][c];
                        c++;
                    }
                }
                r++;
            }

            c0 += block;
        }

        r0 += block;
    }

    return total;
}
