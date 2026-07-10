/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1092
 * Dataset record id: teacher::codenet_26cc4b199afc9ebf_variant_b::grounded_direct_v1
 * sample_id: codenet_26cc4b199afc9ebf_variant_b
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
int sieve_neighborhood_prime_sum(const int *matrix, int rows, int cols,
                                 int max_value, unsigned char *is_prime,
                                 int prime_capacity, int *out_sum) {
    if (!matrix || !is_prime || !out_sum) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || max_value < 0 || prime_capacity <= max_value) {
        return -1;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) {
        is_prime[0] = 0;
    }
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                int row_offset = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int value = matrix[row_offset + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        local_sum += value;
                    }
                }
            }

            out_sum[r * cols + c] = local_sum;
            total += local_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_neighborhood_prime_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int prime_capacity, int *out_sum)
{
    if (!matrix || !is_prime || !out_sum) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || max_value < 0 || prime_capacity <= max_value) {
        return -1;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) {
        is_prime[0] = 0;
    }
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_offset = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int value = matrix[row_offset + nc];
                        if (value >= 0 && value <= max_value && is_prime[value]) {
                            local_sum += value;
                        }
                    }
                }
                out_sum[r * cols + c] = local_sum;
            }
            continue;
        }

        {
            int c = 0;
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_offset = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int value = matrix[row_offset + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        local_sum += value;
                    }
                }
            }
            out_sum[r * cols + c] = local_sum;
        }

        const int *row_m1 = matrix + (r - 1) * cols;
        const int *row_0 = matrix + r * cols;
        const int *row_p1 = matrix + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const uint8_t *prime = (const uint8_t *)is_prime;

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
            vint32m1_t vsum = vzero32;

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_0 + c, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);
                vbool32_t in_range = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v, 0, vl),
                                                         __riscv_vmsle_vx_i32m1_b32(v, max_value, vl), vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, idx, in_range, vl);
                vuint8mf4_t flags = __riscv_vluxei32_v_u8mf4(prime, idx_safe, vl);
                vbool32_t is_p = __riscv_vmsne_vx_u8mf4_b32(flags, 0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vvm_i32m1(vzero32, v, is_p, vl), vl);
            }

            __riscv_vse32_v_i32m1(out_sum + r * cols + c, vsum, vl);

            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_offset = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c_right + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int value = matrix[row_offset + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        local_sum += value;
                    }
                }
            }
            out_sum[r * cols + c_right] = local_sum;
        }
    }

    size_t count = (size_t)rows * (size_t)cols;
    size_t vl = __riscv_vsetvl_e32m1(count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;
    size_t idx = 0;
    while (idx + vl <= count) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out_sum + idx), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += vl;
    }
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int total = (int)__riscv_vmv_x_s_i32m1_i32(red);
    for (; idx < count; ++idx) {
        total += out_sum[idx];
    }

    return total;
}
