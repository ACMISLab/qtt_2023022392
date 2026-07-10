/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4379
 * Dataset record id: teacher::codenet_a902acae51e284b8_variant_b::grounded_direct_v1
 * sample_id: codenet_a902acae51e284b8_variant_b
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
void compute_composite_neighbor_sum(int rows, int cols, int max_value,
                                    const int matrix[rows][cols],
                                    int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                out[r][c] = 0;
            }
        }
        return;
    }

    unsigned char is_prime[max_value + 1];
    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int rb = 0; rb < rows; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int acc = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int v = matrix[nr][nc];
                            if (v >= 2 && v <= max_value && !is_prime[v]) {
                                acc += v;
                            }
                        }
                    }
                    out[r][c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_composite_neighbor_sum(int rows, int cols, int max_value, const int matrix[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vzero, vl);
                c += (int)vl;
            }
        }
        return;
    }

    unsigned char is_prime[max_value + 1];
    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if ((unsigned)nc >= (unsigned)cols) {
                            continue;
                        }
                        int v = matrix[nr][nc];
                        if (v >= 2 && v <= max_value && !is_prime[v]) {
                            acc += v;
                        }
                    }
                }
                out[r][c] = acc;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r != 0 && r != rows - 1 && c != 0 && c != cols - 1) {
                continue;
            }
            int acc = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if ((unsigned)nr >= (unsigned)rows) {
                    continue;
                }
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if ((unsigned)nc >= (unsigned)cols) {
                        continue;
                    }
                    int v = matrix[nr][nc];
                    if (v >= 2 && v <= max_value && !is_prime[v]) {
                        acc += v;
                    }
                }
            }
            out[r][c] = acc;
        }
    }

    const uint8_t *prime_base = (const uint8_t *)is_prime;
    const uint32_t max_u = (uint32_t)max_value;

    for (int r = 1; r < rows - 1; ++r) {
        const uint32_t *row_m1 = (const uint32_t *)(const void *)matrix[r - 1];
        const uint32_t *row_0 = (const uint32_t *)(const void *)matrix[r];
        const uint32_t *row_p1 = (const uint32_t *)(const void *)matrix[r + 1];
        uint32_t *dst_row = (uint32_t *)(void *)out[r];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - c));

            vuint32m4_t v0 = __riscv_vle32_v_u32m4(row_m1 + c - 1, vl);
            vuint32m4_t v1 = __riscv_vle32_v_u32m4(row_m1 + c, vl);
            vuint32m4_t v2 = __riscv_vle32_v_u32m4(row_m1 + c + 1, vl);
            vuint32m4_t v3 = __riscv_vle32_v_u32m4(row_0 + c - 1, vl);
            vuint32m4_t v4 = __riscv_vle32_v_u32m4(row_0 + c, vl);
            vuint32m4_t v5 = __riscv_vle32_v_u32m4(row_0 + c + 1, vl);
            vuint32m4_t v6 = __riscv_vle32_v_u32m4(row_p1 + c - 1, vl);
            vuint32m4_t v7 = __riscv_vle32_v_u32m4(row_p1 + c, vl);
            vuint32m4_t v8 = __riscv_vle32_v_u32m4(row_p1 + c + 1, vl);

            vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0u, vl);
            vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0u, vl);

            vbool8_t m;
            vuint8m1_t f;
            vbool8_t m_comp;

            m = __riscv_vmsleu_vx_u32m4_b8(v0, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v0, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v0, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v0, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v1, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v1, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v1, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v1, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v2, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v2, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v2, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v2, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v3, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v3, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v3, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v3, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v4, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v4, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v4, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v4, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v5, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v5, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v5, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v5, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v6, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v6, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v6, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v6, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v7, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v7, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v7, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v7, vl);

            m = __riscv_vmsleu_vx_u32m4_b8(v8, max_u, vl);
            f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v8, vl);
            m_comp = __riscv_vmand_mm_b8(m, __riscv_vmsgtu_vx_u32m4_b8(v8, 1u, vl), vl);
            m_comp = __riscv_vmand_mm_b8(m_comp, __riscv_vmnot_m_b8(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), vl), vl);
            acc = __riscv_vadd_vv_u32m4_mu(m_comp, acc, acc, v8, vl);

            __riscv_vse32_v_u32m4(dst_row + c, acc, vl);
            c += (int)vl;
        }
    }
}
