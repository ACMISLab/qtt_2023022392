/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7092
 * Dataset record id: teacher::codenet_caf3a4656ab08153_variant_b::grounded_direct_v1
 * sample_id: codenet_caf3a4656ab08153_variant_b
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
void prime_block_stencil(int rows, int cols, const int src[rows][cols], int amax, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (amax < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int center = src[r][c];
                int left = (c > 0) ? src[r][c - 1] : center;
                int up = (r > 0) ? src[r - 1][c] : center;
                dst[r][c] = center + (center - left) + (center - up);
            }
        }
        return;
    }

    unsigned char is_prime[amax + 1];
    for (int i = 0; i <= amax; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= amax / i; ++i) {
        if (is_prime[i]) {
            for (int j = 2 * i; j <= amax; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 3) {
            int prime_sum = 0;
            int prime_cnt = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 3 && c < cols; ++c) {
                    int v = src[r][c];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v <= amax && is_prime[v]) {
                        prime_sum += src[r][c];
                        ++prime_cnt;
                    }
                }
            }

            int block_bias = (prime_cnt > 0) ? (prime_sum / prime_cnt) : 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 3 && c < cols; ++c) {
                    int center = src[r][c];
                    int right = (c + 1 < cols) ? src[r][c + 1] : center;
                    int down = (r + 1 < rows) ? src[r + 1][c] : center;
                    dst[r][c] = block_bias + (right - center) + (down - center);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_block_stencil(int rows, int cols, const int src[rows][cols], int amax, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (amax < 2) {
        for (int r = 0; r < rows; ++r) {
            int center0 = src[r][0];
            int left0 = center0;
            int up0 = (r > 0) ? src[r - 1][0] : center0;
            dst[r][0] = center0 + (center0 - left0) + (center0 - up0);

            int c = 1;
            if (r == 0) {
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(&src[r][c], vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(&src[r][c - 1], vl);
                    vint32m1_t v2center = __riscv_vmul_vx_i32m1(vcenter, 2, vl);
                    vint32m1_t vnegleft = __riscv_vmul_vx_i32m1(vleft, -1, vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(v2center, vnegleft, vl);
                    __riscv_vse32_v_i32m1(&dst[r][c], vout, vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(&src[r][c], vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(&src[r][c - 1], vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1(&src[r - 1][c], vl);
                    vint32m1_t v3center = __riscv_vmul_vx_i32m1(vcenter, 3, vl);
                    vint32m1_t vnegleft = __riscv_vmul_vx_i32m1(vleft, -1, vl);
                    vint32m1_t vnegup = __riscv_vmul_vx_i32m1(vup, -1, vl);
                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(v3center, vnegleft, vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(vtmp, vnegup, vl);
                    __riscv_vse32_v_i32m1(&dst[r][c], vout, vl);
                    c += (int)vl;
                }
            }
        }
        return;
    }

    unsigned char is_prime[amax + 1];
    const int nprime = amax + 1;
    for (int i = 0; i < nprime;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(nprime - i));
        vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1((uint8_t *)is_prime + i, vones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= amax / i; ++i) {
        if (is_prime[i]) {
            int j = 2 * i;
            size_t remaining = (size_t)(((amax - j) / i) + 1);
            uint8_t *base = (uint8_t *)is_prime + j;
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0u, vl);
                __riscv_vsse8_v_u8m1(base, byte_stride, vzero, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)i;
                remaining -= vl;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 3) {
            int c_end = bc + 3;
            if (c_end > cols) {
                c_end = cols;
            }

            int prime_sum = 0;
            int prime_cnt = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = src[r][c];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v <= amax && is_prime[v]) {
                        prime_sum += src[r][c];
                        ++prime_cnt;
                    }
                }
            }

            int block_bias = (prime_cnt > 0) ? (prime_sum / prime_cnt) : 0;

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                int vec_end = c_end;
                int right_bound = cols - 1;
                if (vec_end > right_bound) {
                    vec_end = right_bound;
                }

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(&src[r][c], vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(&src[r][c + 1], vl);
                    vint32m1_t vdown;
                    if (r + 1 < rows) {
                        vdown = __riscv_vle32_v_i32m1(&src[r + 1][c], vl);
                    } else {
                        vdown = vcenter;
                    }
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vright, vdown, vl);
                    vint32m1_t vneg2center = __riscv_vmul_vx_i32m1(vcenter, -2, vl);
                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vsum, vneg2center, vl);
                    vint32m1_t vout = __riscv_vadd_vx_i32m1(vtmp, block_bias, vl);
                    __riscv_vse32_v_i32m1(&dst[r][c], vout, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int center = src[r][c];
                    int right = (c + 1 < cols) ? src[r][c + 1] : center;
                    int down = (r + 1 < rows) ? src[r + 1][c] : center;
                    dst[r][c] = block_bias + (right - center) + (down - center);
                }
            }
        }
    }
}
