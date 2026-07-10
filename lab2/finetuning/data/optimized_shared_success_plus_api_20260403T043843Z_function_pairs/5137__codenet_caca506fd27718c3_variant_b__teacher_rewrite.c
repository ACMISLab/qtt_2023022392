/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5137
 * Dataset record id: teacher::codenet_caca506fd27718c3_variant_b::grounded_direct_v1
 * sample_id: codenet_caca506fd27718c3_variant_b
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
int prime_density_3x3(const int *matrix, int rows, int cols, int max_value, int *density) {
    if (matrix == 0 || density == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return -1;
    }

    unsigned char prime[max_value + 1];
    prime[0] = 0;
    if (max_value >= 1) {
        prime[1] = 0;
    }
    for (int i = 2; i <= max_value; ++i) {
        prime[i] = 1;
    }
    for (int i = 2; i <= max_value / i; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (int j = i * i; j <= max_value; j += i) {
            prime[j] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int count = 0;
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
                    if (v >= 0 && v <= max_value && prime[v]) {
                        ++count;
                    }
                }
            }
            density[r * cols + c] = count;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_density_3x3(const int *matrix, int rows, int cols, int max_value, int *density)
{
    if (matrix == 0 || density == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return -1;
    }

    unsigned char prime[max_value + 1];
    prime[0] = 0;
    if (max_value >= 1) {
        prime[1] = 0;
    }
    for (int i = 2; i <= max_value; ++i) {
        prime[i] = 1;
    }
    for (int i = 2; i <= max_value / i; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (int j = i * i; j <= max_value; j += i) {
            prime[j] = 0;
        }
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev = buf0;
    int *cur = buf1;
    int *next = buf2;

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(prev + c), vz, vl);
        c += (int)vl;
    }

    const int *src_row = matrix;
    for (int c = 0; c < cols; ++c) {
        int v = src_row[c];
        cur[c] = (v >= 0 && v <= max_value && prime[v]) ? 1 : 0;
    }

    if (rows > 1) {
        src_row = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = src_row[c];
            next[c] = (v >= 0 && v <= max_value && prime[v]) ? 1 : 0;
        }
    } else {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(next + c), vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;

        if (r > 0 && r + 1 < rows && cols > 2) {
            int last = cols - 1;

            density[base] = prev[0] + prev[1] + cur[0] + cur[1] + next[0] + next[1];

            int c = 1;
            while (c <= cols - 2) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));

                vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + c - 1, vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + c, vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + c + 1, vl);
                vint32m1_t c0 = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(cur + c + 1, vl);
                vint32m1_t n0 = __riscv_vle32_v_i32m1(next + c - 1, vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(next + c, vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(next + c + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                __riscv_vse32_v_i32m1(density + base + c, sum, vl);
                c += (int)vl;
            }

            density[base + last] =
                prev[last - 1] + prev[last] +
                cur[last - 1] + cur[last] +
                next[last - 1] + next[last];
        } else {
            for (int c = 0; c < cols; ++c) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
                int count = 0;

                if (r > 0) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        count += prev[cc];
                    }
                }
                for (int cc = c0; cc <= c1; ++cc) {
                    count += cur[cc];
                }
                if (r + 1 < rows) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        count += next[cc];
                    }
                }

                density[base + c] = count;
            }
        }

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = cur;
            cur = next;
            next = tmp;

            if (r + 2 < rows) {
                src_row = matrix + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int v = src_row[c];
                    next[c] = (v >= 0 && v <= max_value && prime[v]) ? 1 : 0;
                }
            } else {
                for (int c = 0; c < cols;) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
                    vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
                    __riscv_vse32_v_i32m8((int32_t *)(next + c), vz, vl);
                    c += (int)vl;
                }
            }
        }
    }

    return 0;
}
