/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5100
 * Dataset record id: teacher::codenet_c808ef29ff4ab3c9_variant_b::grounded_direct_v1
 * sample_id: codenet_c808ef29ff4ab3c9_variant_b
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
void build_prime_neighbor_map(const int *src, int rows, int cols, int max_value, unsigned char *prime, int *dst) {
    if (rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int p = 2; (long long)p * p <= max_value; ++p) {
        if (!prime[p]) {
            continue;
        }
        for (int k = p * p; k <= max_value; k += p) {
            prime[k] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int total = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[row_off + cc];
                    if (v >= 0 && v <= max_value && prime[v]) {
                        total += 1;
                    }
                }
            }
            dst[r * cols + c] = total;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighbor_map(const int *src, int rows, int cols, int max_value, unsigned char *prime, int *dst)
{
    if (rows <= 0 || cols <= 0 || max_value < 1) {
        return;
    }

    const size_t prime_len = (size_t)max_value + 1;
    size_t i = 0;
    while (i < prime_len) {
        size_t vl = __riscv_vsetvl_e8m8(prime_len - i);
        vuint8m8_t ones = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(prime + i, ones, vl);
        i += vl;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p <= max_value; ++p) {
        if (!prime[p]) {
            continue;
        }
        for (int k = p * p; k <= max_value; k += p) {
            prime[k] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int total = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = src[row_off + cc];
                        if (v >= 0 && v <= max_value && prime[v]) {
                            total += 1;
                        }
                    }
                }
                dst[r * cols + c] = total;
            }
            continue;
        }

        {
            int c = 0;
            int total = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int row_off = rr * cols;
                for (int cc = c; cc <= c + 1; ++cc) {
                    int v = src[row_off + cc];
                    if (v >= 0 && v <= max_value && prime[v]) {
                        total += 1;
                    }
                }
            }
            dst[r * cols + c] = total;
        }

        const int *row_ptrs[3];
        row_ptrs[0] = src + (r - 1) * cols;
        row_ptrs[1] = src + r * cols;
        row_ptrs[2] = src + (r + 1) * cols;

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - c));
            vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vl);

            for (int rr = 0; rr < 3; ++rr) {
                const int *base = row_ptrs[rr] + c;

                for (int off = -1; off <= 1; ++off) {
                    const vint32m4_t v = __riscv_vle32_v_i32m4(base + off, vl);
                    const vint32m4_t v_nonneg = __riscv_vmax_vx_i32m4(v, 0, vl);

                    const vbool8_t m_oob = __riscv_vmsgt_vx_i32m4_b8(v_nonneg, max_value, vl);
                    const vint32m4_t idx_i32 = __riscv_vmerge_vxm_i32m4(v_nonneg, 0, m_oob, vl);
                    const vuint32m4_t idx = __riscv_vreinterpret_v_i32m4_u32m4(idx_i32);

                    const vuint8m1_t p8 = __riscv_vloxei32_v_u8m1((const unsigned char *)prime, idx, vl);
                    const vuint16m2_t p16 = __riscv_vzext_vf2_u16m2(p8, vl);
                    const vuint32m4_t p32 = __riscv_vzext_vf2_u32m4(p16, vl);
                    acc = __riscv_vadd_vv_i32m4(acc, __riscv_vreinterpret_v_u32m4_i32m4(p32), vl);
                }
            }

            __riscv_vse32_v_i32m4(dst + r * cols + c, acc, vl);
            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int total = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int row_off = rr * cols;
                for (int cc = c_right - 1; cc <= c_right; ++cc) {
                    int v = src[row_off + cc];
                    if (v >= 0 && v <= max_value && prime[v]) {
                        total += 1;
                    }
                }
            }
            dst[r * cols + c_right] = total;
        }
    }
}
