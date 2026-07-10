/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2296
 * Dataset record id: teacher::codenet_5301e3cc3d6ada30_variant_b::grounded_direct_v1
 * sample_id: codenet_5301e3cc3d6ada30_variant_b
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
int prime_neighborhood_score_blocked(const int *matrix, int rows, int cols, int limit, unsigned char *is_prime, int *score) {
    if (matrix == 0 || is_prime == 0 || score == 0 || rows <= 0 || cols <= 0 || limit < 0) {
        return -1;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (limit >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i <= limit / i; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int total = 0;
    int total_cells = rows * cols;
    for (int idx = 0; idx < total_cells; ++idx) {
        score[idx] = 0;
    }

    const int tile_r = 4;
    const int tile_c = 4;

    for (int br = 1; br < rows - 1; br += tile_r) {
        int r_stop = br + tile_r;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += tile_c) {
            int c_stop = bc + tile_c;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (int r = br; r < r_stop; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_stop; ++c) {
                    int local = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int *row_ptr = matrix + (r + dr) * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int v = row_ptr[c + dc];
                            if ((unsigned int)v <= (unsigned int)limit && is_prime[v]) {
                                local += 1;
                            }
                        }
                    }
                    score[base + c] = local;
                    total += local;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_score_blocked(const int *matrix, int rows, int cols, int limit, unsigned char *is_prime, int *score)
{
    if (matrix == 0 || is_prime == 0 || score == 0 || rows <= 0 || cols <= 0 || limit < 0) {
        return -1;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (limit >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i <= limit / i; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int total_cells = rows * cols;

    int idx = 0;
    while (idx < total_cells) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total_cells - idx));
        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4(score + idx, vzero, vl);
        idx += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vtotal = __riscv_vmv_v_x_u32m4(0, vlmax);

    const uint32_t limit_u = (uint32_t)limit;
    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = matrix + (r - 1) * cols;
        const int *row0 = matrix + r * cols;
        const int *rowp1 = matrix + (r + 1) * cols;
        int *score_row = score + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - c));

            vint32m4_t v00 = __riscv_vle32_v_i32m4(rowm1 + (c - 1), vl);
            vint32m4_t v01 = __riscv_vle32_v_i32m4(rowm1 + c, vl);
            vint32m4_t v02 = __riscv_vle32_v_i32m4(rowm1 + (c + 1), vl);
            vint32m4_t v10 = __riscv_vle32_v_i32m4(row0 + (c - 1), vl);
            vint32m4_t v11 = __riscv_vle32_v_i32m4(row0 + c, vl);
            vint32m4_t v12 = __riscv_vle32_v_i32m4(row0 + (c + 1), vl);
            vint32m4_t v20 = __riscv_vle32_v_i32m4(rowp1 + (c - 1), vl);
            vint32m4_t v21 = __riscv_vle32_v_i32m4(rowp1 + c, vl);
            vint32m4_t v22 = __riscv_vle32_v_i32m4(rowp1 + (c + 1), vl);

            vuint32m4_t u00 = __riscv_vreinterpret_v_i32m4_u32m4(v00);
            vuint32m4_t u01 = __riscv_vreinterpret_v_i32m4_u32m4(v01);
            vuint32m4_t u02 = __riscv_vreinterpret_v_i32m4_u32m4(v02);
            vuint32m4_t u10 = __riscv_vreinterpret_v_i32m4_u32m4(v10);
            vuint32m4_t u11 = __riscv_vreinterpret_v_i32m4_u32m4(v11);
            vuint32m4_t u12 = __riscv_vreinterpret_v_i32m4_u32m4(v12);
            vuint32m4_t u20 = __riscv_vreinterpret_v_i32m4_u32m4(v20);
            vuint32m4_t u21 = __riscv_vreinterpret_v_i32m4_u32m4(v21);
            vuint32m4_t u22 = __riscv_vreinterpret_v_i32m4_u32m4(v22);

            vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
            vuint8m1_t cnt8 = vzero8;

            vbool8_t m00 = __riscv_vmsleu_vx_u32m4_b8(u00, limit_u, vl);
            vbool8_t m01 = __riscv_vmsleu_vx_u32m4_b8(u01, limit_u, vl);
            vbool8_t m02 = __riscv_vmsleu_vx_u32m4_b8(u02, limit_u, vl);
            vbool8_t m10 = __riscv_vmsleu_vx_u32m4_b8(u10, limit_u, vl);
            vbool8_t m11 = __riscv_vmsleu_vx_u32m4_b8(u11, limit_u, vl);
            vbool8_t m12 = __riscv_vmsleu_vx_u32m4_b8(u12, limit_u, vl);
            vbool8_t m20 = __riscv_vmsleu_vx_u32m4_b8(u20, limit_u, vl);
            vbool8_t m21 = __riscv_vmsleu_vx_u32m4_b8(u21, limit_u, vl);
            vbool8_t m22 = __riscv_vmsleu_vx_u32m4_b8(u22, limit_u, vl);

            vuint8m1_t p00 = __riscv_vluxei32_v_u8m1_m(m00, (const uint8_t *)is_prime, u00, vl);
            vuint8m1_t p01 = __riscv_vluxei32_v_u8m1_m(m01, (const uint8_t *)is_prime, u01, vl);
            vuint8m1_t p02 = __riscv_vluxei32_v_u8m1_m(m02, (const uint8_t *)is_prime, u02, vl);
            vuint8m1_t p10 = __riscv_vluxei32_v_u8m1_m(m10, (const uint8_t *)is_prime, u10, vl);
            vuint8m1_t p11 = __riscv_vluxei32_v_u8m1_m(m11, (const uint8_t *)is_prime, u11, vl);
            vuint8m1_t p12 = __riscv_vluxei32_v_u8m1_m(m12, (const uint8_t *)is_prime, u12, vl);
            vuint8m1_t p20 = __riscv_vluxei32_v_u8m1_m(m20, (const uint8_t *)is_prime, u20, vl);
            vuint8m1_t p21 = __riscv_vluxei32_v_u8m1_m(m21, (const uint8_t *)is_prime, u21, vl);
            vuint8m1_t p22 = __riscv_vluxei32_v_u8m1_m(m22, (const uint8_t *)is_prime, u22, vl);

            p00 = __riscv_vmerge_vvm_u8m1(vzero8, p00, m00, vl);
            p01 = __riscv_vmerge_vvm_u8m1(vzero8, p01, m01, vl);
            p02 = __riscv_vmerge_vvm_u8m1(vzero8, p02, m02, vl);
            p10 = __riscv_vmerge_vvm_u8m1(vzero8, p10, m10, vl);
            p11 = __riscv_vmerge_vvm_u8m1(vzero8, p11, m11, vl);
            p12 = __riscv_vmerge_vvm_u8m1(vzero8, p12, m12, vl);
            p20 = __riscv_vmerge_vvm_u8m1(vzero8, p20, m20, vl);
            p21 = __riscv_vmerge_vvm_u8m1(vzero8, p21, m21, vl);
            p22 = __riscv_vmerge_vvm_u8m1(vzero8, p22, m22, vl);

            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p00, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p01, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p02, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p10, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p11, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p12, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p20, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p21, vl);
            cnt8 = __riscv_vadd_vv_u8m1(cnt8, p22, vl);

            vuint32m4_t cnt32 = __riscv_vzext_vf4_u32m4(cnt8, vl);
            __riscv_vse32_v_i32m4(score_row + c, __riscv_vreinterpret_v_u32m4_i32m4(cnt32), vl);
            vtotal = __riscv_vadd_vv_u32m4(vtotal, cnt32, vl);

            c += (int)vl;
        }
    }

    vuint32m1_t s0 = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vtotal, s0, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
