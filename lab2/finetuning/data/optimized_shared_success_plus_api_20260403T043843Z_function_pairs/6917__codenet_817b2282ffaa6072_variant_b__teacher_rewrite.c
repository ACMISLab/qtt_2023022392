/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6917
 * Dataset record id: teacher::codenet_817b2282ffaa6072_variant_b::grounded_direct_v1
 * sample_id: codenet_817b2282ffaa6072_variant_b
 * split: val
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
void prime_tile_neighbor_score(const int *src, int rows, int cols, int max_value, int *dst) {
    const int cap = 8191;
    const int tile_h = 4;
    const int tile_w = 4;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        for (int i = 0; i < rows * cols; ++i) {
            dst[i] = 0;
        }
        return;
    }

    if (max_value > cap) {
        max_value = cap;
    }

    unsigned char is_prime[8192];
    is_prime[0] = 0;
    is_prime[1] = 0;
    for (int i = 2; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    for (int i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int tile_prime_sum = 0;
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = src[base + c];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v <= max_value && is_prime[v]) {
                        tile_prime_sum += v;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int neighbor_sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int nbase = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            int v = src[nbase + cc];
                            if (v < 0) {
                                v = -v;
                            }
                            if (v <= max_value && is_prime[v]) {
                                neighbor_sum += v;
                            }
                        }
                    }
                    dst[r * cols + c] = tile_prime_sum + neighbor_sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_tile_neighbor_score(const int *src, int rows, int cols, int max_value, int *dst)
{
    const int cap = 8191;
    const int tile_h = 4;
    const int tile_w = 4;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    if (max_value > cap) {
        max_value = cap;
    }

    unsigned char is_prime[8192];
    is_prime[0] = 0;
    is_prime[1] = 0;
    for (int i = 2; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    for (int i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int total = rows * cols;
    int prime_buf[total];
    for (int i = 0; i < total; ++i) {
        int v = src[i];
        if (v < 0) {
            v = -v;
        }
        if (v <= max_value && is_prime[v]) {
            prime_buf[i] = v;
        } else {
            prime_buf[i] = 0;
        }
    }

    if (cols == 1) {
        for (int r = 0; r < rows; ++r) {
            int s = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            if (r0 < 0) {
                r0 = 0;
            }
            if (r1 >= rows) {
                r1 = rows - 1;
            }
            for (int rr = r0; rr <= r1; ++rr) {
                s += prime_buf[rr * cols];
            }
            dst[r] = s;
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            int *dst_row = dst + r * cols;
            int r0 = r - 1;
            int r1 = r + 1;
            if (r0 < 0) {
                r0 = 0;
            }
            if (r1 >= rows) {
                r1 = rows - 1;
            }

            int left_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *rowp = prime_buf + rr * cols;
                left_sum += rowp[0] + rowp[1];
            }
            dst_row[0] = left_sum;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *rowp = prime_buf + rr * cols;
                    vint32m1_t vlft = __riscv_vle32_v_i32m1(rowp + c - 1, vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(rowp + c, vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1(rowp + c + 1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vlft, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vmid, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vrgt, vl);
                }
                __riscv_vse32_v_i32m1(dst_row + c, vacc, vl);
                c += (int)vl;
            }

            int right_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *rowp = prime_buf + rr * cols;
                right_sum += rowp[cols - 2] + rowp[cols - 1];
            }
            dst_row[cols - 1] = right_sum;
        }
    }

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int tile_prime_sum = 0;
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    tile_prime_sum += prime_buf[base + c];
                }
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1(dst + base + c, vl);
                    vcur = __riscv_vadd_vx_i32m1(vcur, tile_prime_sum, vl);
                    __riscv_vse32_v_i32m1(dst + base + c, vcur, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
