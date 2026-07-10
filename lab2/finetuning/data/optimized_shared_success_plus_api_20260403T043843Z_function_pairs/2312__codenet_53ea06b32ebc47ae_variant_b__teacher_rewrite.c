/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2312
 * Dataset record id: teacher::codenet_53ea06b32ebc47ae_variant_b::grounded_direct_v1
 * sample_id: codenet_53ea06b32ebc47ae_variant_b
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
int build_prime_neighbor_map(const int *matrix, int rows, int cols, int radius, int *out) {
    enum { MAX_SIEVE = 200000 };
    unsigned char composite[MAX_SIEVE + 1];
    int prime_prefix[MAX_SIEVE + 1];
    int prime_cells = 0;

    if (!matrix || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    for (int i = 0; i <= MAX_SIEVE; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int i = 2; i <= MAX_SIEVE; ++i) {
        if (!composite[i] && (long long)i * (long long)i <= MAX_SIEVE) {
            for (int j = i * i; j <= MAX_SIEVE; j += i) {
                composite[j] = 1;
            }
        }
    }

    prime_prefix[0] = 0;
    for (int i = 1; i <= MAX_SIEVE; ++i) {
        prime_prefix[i] = prime_prefix[i - 1] + (composite[i] == 0);
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[row_base + c];
            int is_prime = 0;

            if (v >= 2) {
                if (v <= MAX_SIEVE) {
                    is_prime = (prime_prefix[v] != prime_prefix[v - 1]);
                } else if ((v & 1) != 0) {
                    is_prime = 1;
                    for (int d = 3; (long long)d * (long long)d <= v; d += 2) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }

            out[row_base + c] = is_prime;
            prime_cells += is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            int sum = 0;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += out[base + cc] & 1;
                }
            }

            out[row_base + c] = (sum << 1) | (out[row_base + c] & 1);
        }
    }

    for (int i = 0; i < rows * cols; ++i) {
        out[i] >>= 1;
    }

    return prime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_neighbor_map(const int *matrix, int rows, int cols, int radius, int *out) {
    const int MAX_SIEVE = 200000;
    unsigned char composite[200001];
    int prime_prefix[200001];
    int prime_cells = 0;

    if (!matrix || !out || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    {
        uint8_t *comp = (uint8_t *)composite;
        int i = 0;
        while (i <= MAX_SIEVE) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(MAX_SIEVE + 1 - i));
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(comp + i, vz, vl);
            i += (int)vl;
        }
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int i = 2; i <= MAX_SIEVE; ++i) {
        if (!composite[i] && (long long)i * (long long)i <= MAX_SIEVE) {
            for (int j = i * i; j <= MAX_SIEVE; j += i) {
                composite[j] = 1;
            }
        }
    }

    prime_prefix[0] = 0;
    for (int i = 1; i <= MAX_SIEVE; ++i) {
        prime_prefix[i] = prime_prefix[i - 1] + (composite[i] == 0);
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vprime_count = __riscv_vmv_v_x_i32m1(0, vlmax);
    int slow_prime_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t v_in = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_base + c), vl);
            vbool32_t mask_ge2 = __riscv_vmsge_vx_i32m1_b32(v_in, 2, vl);
            vbool32_t mask_lemax = __riscv_vmsle_vx_i32m1_b32(v_in, MAX_SIEVE, vl);
            vbool32_t mask_inrange = __riscv_vmand_mm_b32(mask_ge2, mask_lemax, vl);

            vint32m1_t v_clip = __riscv_vmax_vx_i32m1(v_in, 1, vl);
            v_clip = __riscv_vmin_vx_i32m1(v_clip, MAX_SIEVE, vl);
            vint32m1_t v_clip_m1 = __riscv_vsub_vx_i32m1(v_clip, 1, vl);

            vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v_clip);
            vuint32m1_t idx_m1 = __riscv_vreinterpret_v_i32m1_u32m1(v_clip_m1);
            vuint32m1_t off = __riscv_vmul_vx_u32m1(idx, (unsigned)sizeof(int), vl);
            vuint32m1_t off_m1 = __riscv_vmul_vx_u32m1(idx_m1, (unsigned)sizeof(int), vl);

            vint32m1_t pv = __riscv_vluxei32_v_i32m1((const int32_t *)prime_prefix, off, vl);
            vint32m1_t pv_m1 = __riscv_vluxei32_v_i32m1((const int32_t *)prime_prefix, off_m1, vl);

            vbool32_t mask_diff = __riscv_vmsne_vv_i32m1_b32(pv, pv_m1, vl);
            vbool32_t mask_prime = __riscv_vmand_mm_b32(mask_diff, mask_inrange, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vprime = __riscv_vmerge_vxm_i32m1(vzero, 1, mask_prime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + row_base + c), vprime, vl);
            vprime_count = __riscv_vadd_vv_i32m1(vprime_count, vprime, vl);

            for (size_t k = 0; k < vl; ++k) {
                int v = matrix[row_base + c + (int)k];
                if (v > MAX_SIEVE && (v & 1) != 0) {
                    int is_prime = 1;
                    for (int d = 3; (long long)d * (long long)d <= v; d += 2) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    out[row_base + c + (int)k] = is_prime;
                    slow_prime_cells += is_prime;
                }
            }

            c += (int)vl;
        }
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vprime_count, v_zero, vlmax);
    int32_t tmp;
    __riscv_vse32_v_i32m1(&tmp, v_sum, 1);
    prime_cells = (int)tmp + slow_prime_cells;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            int sum = 0;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += out[base + cc] & 1;
                }
            }

            out[row_base + c] = (sum << 1) | (out[row_base + c] & 1);
        }
    }

    for (int i = 0; i < rows * cols; ++i) {
        out[i] >>= 1;
    }

    return prime_cells;
}
