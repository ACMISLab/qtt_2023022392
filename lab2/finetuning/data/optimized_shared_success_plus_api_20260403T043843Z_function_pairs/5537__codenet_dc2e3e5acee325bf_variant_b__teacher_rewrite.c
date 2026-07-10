/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5537
 * Dataset record id: teacher::codenet_dc2e3e5acee325bf_variant_b::grounded_direct_v1
 * sample_id: codenet_dc2e3e5acee325bf_variant_b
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
void accumulate_prime_neighbors_blocked(const int *matrix, int rows, int cols, int max_value, int *is_prime, int *out) {
    if (!matrix || !is_prime || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = (br + 4 < rows) ? (br + 4) : rows;
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = (bc + 4 < cols) ? (bc + 4) : cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int row_base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int v = matrix[row_base + nc];
                            if (v >= 0 && v <= max_value && is_prime[v]) {
                                sum += v;
                            }
                        }
                    }
                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighbors_blocked(const int *matrix, int rows, int cols, int max_value, int *is_prime, int *out)
{
    if (!matrix || !is_prime || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    const size_t total = (size_t)max_value + 1u;
    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)is_prime + i, vone, vl);
        i += vl;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * (long long)p <= (long long)max_value; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= max_value; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    const int32_t *prime = (const int32_t *)is_prime;

    for (int r = 0; r < rows; ++r) {
        const int out_base = r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base] = sum;
            continue;
        }

        {
            int sum = 0;
            const int c = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base] = sum;
        }

        {
            int sum = 0;
            const int c = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base + c] = sum;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                const int row_base = nr * cols;
                const int *base = matrix + row_base + c;

                for (int dc = -1; dc <= 1; ++dc) {
                    vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(base + dc), vl);

                    vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vv, 0, vl);
                    m = __riscv_vmand_mm_b32(m, __riscv_vmsle_vx_i32m1_b32(vv, max_value, vl), vl);

                    vuint32m1_t v_u = __riscv_vreinterpret_v_i32m1_u32m1(vv);
                    vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(v_u, 2, vl);
                    vint32m1_t vprime = __riscv_vloxei32_v_i32m1_m(m, prime, vbytes, vl);

                    vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl);
                    m = __riscv_vmand_mm_b32(m, mprime, vl);

                    vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vv, m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + out_base + c), vsum, vl);
            c += (int)vl;
        }
    }
}
