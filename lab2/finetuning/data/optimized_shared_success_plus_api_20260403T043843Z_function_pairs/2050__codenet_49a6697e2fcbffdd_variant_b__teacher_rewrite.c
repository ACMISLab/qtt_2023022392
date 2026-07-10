/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2050
 * Dataset record id: teacher::codenet_49a6697e2fcbffdd_variant_b::grounded_direct_v1
 * sample_id: codenet_49a6697e2fcbffdd_variant_b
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
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value,
                              int block_rows, int block_cols,
                              unsigned char *prime_table, int *out_sum) {
    if (rows <= 0 || cols <= 0 || max_value < 1 || matrix == 0 || prime_table == 0 || out_sum == 0) {
        return;
    }

    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_table[i] = 1;
    }
    prime_table[0] = 0;
    if (max_value >= 1) {
        prime_table[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (prime_table[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                prime_table[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;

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
                            if (v >= 0 && v <= max_value && prime_table[v]) {
                                acc += v;
                            }
                        }
                    }

                    out_sum[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value, int block_rows, int block_cols, unsigned char *prime_table, int *out_sum)
{
    if (rows <= 0 || cols <= 0 || max_value < 1 || matrix == 0 || prime_table == 0 || out_sum == 0) {
        return;
    }

    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_table[i] = 1;
    }
    prime_table[0] = 0;
    if (max_value >= 1) {
        prime_table[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (prime_table[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                prime_table[j] = 0;
            }
        }
    }

    const uint8_t *prime_u8 = (const uint8_t *)prime_table;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                for (; c < vec_start; ++c) {
                    int acc = 0;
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
                            if (v >= 0 && v <= max_value && prime_table[v]) {
                                acc += v;
                            }
                        }
                    }
                    out_sum[r * cols + c] = acc;
                }

                if (r > 0 && r + 1 < rows && vec_start < vec_end) {
                    c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        const int *rowm1 = matrix + (r - 1) * cols + (c - 1);
                        const int *row0 = matrix + r * cols + (c - 1);
                        const int *rowp1 = matrix + (r + 1) * cols + (c - 1);

                        vint32m1_t v00 = __riscv_vle32_v_i32m1(rowm1, vl);
                        vint32m1_t v01 = __riscv_vle32_v_i32m1(rowm1 + 1, vl);
                        vint32m1_t v02 = __riscv_vle32_v_i32m1(rowm1 + 2, vl);
                        vint32m1_t v10 = __riscv_vle32_v_i32m1(row0, vl);
                        vint32m1_t v11 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                        vint32m1_t v12 = __riscv_vle32_v_i32m1(row0 + 2, vl);
                        vint32m1_t v20 = __riscv_vle32_v_i32m1(rowp1, vl);
                        vint32m1_t v21 = __riscv_vle32_v_i32m1(rowp1 + 1, vl);
                        vint32m1_t v22 = __riscv_vle32_v_i32m1(rowp1 + 2, vl);

                        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

                        vbool32_t m00 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v00, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v00, max_value, vl), vl);
                        vuint32m1_t i00 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v00, m00, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p00 = __riscv_vluxei32_v_u8mf4(prime_u8, i00, vl);
                        vbool32_t k00 = __riscv_vmand_mm_b32(m00, __riscv_vmsne_vx_u8mf4_b32(p00, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s00 = __riscv_vmerge_vvm_i32m1(vzero32, v00, k00, vl);

                        vbool32_t m01 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v01, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v01, max_value, vl), vl);
                        vuint32m1_t i01 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v01, m01, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p01 = __riscv_vluxei32_v_u8mf4(prime_u8, i01, vl);
                        vbool32_t k01 = __riscv_vmand_mm_b32(m01, __riscv_vmsne_vx_u8mf4_b32(p01, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s01 = __riscv_vmerge_vvm_i32m1(vzero32, v01, k01, vl);

                        vbool32_t m02 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v02, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v02, max_value, vl), vl);
                        vuint32m1_t i02 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v02, m02, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p02 = __riscv_vluxei32_v_u8mf4(prime_u8, i02, vl);
                        vbool32_t k02 = __riscv_vmand_mm_b32(m02, __riscv_vmsne_vx_u8mf4_b32(p02, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s02 = __riscv_vmerge_vvm_i32m1(vzero32, v02, k02, vl);

                        vbool32_t m10 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v10, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v10, max_value, vl), vl);
                        vuint32m1_t i10 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v10, m10, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p10 = __riscv_vluxei32_v_u8mf4(prime_u8, i10, vl);
                        vbool32_t k10 = __riscv_vmand_mm_b32(m10, __riscv_vmsne_vx_u8mf4_b32(p10, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s10 = __riscv_vmerge_vvm_i32m1(vzero32, v10, k10, vl);

                        vbool32_t m11 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v11, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v11, max_value, vl), vl);
                        vuint32m1_t i11 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v11, m11, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p11 = __riscv_vluxei32_v_u8mf4(prime_u8, i11, vl);
                        vbool32_t k11 = __riscv_vmand_mm_b32(m11, __riscv_vmsne_vx_u8mf4_b32(p11, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s11 = __riscv_vmerge_vvm_i32m1(vzero32, v11, k11, vl);

                        vbool32_t m12 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v12, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v12, max_value, vl), vl);
                        vuint32m1_t i12 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v12, m12, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p12 = __riscv_vluxei32_v_u8mf4(prime_u8, i12, vl);
                        vbool32_t k12 = __riscv_vmand_mm_b32(m12, __riscv_vmsne_vx_u8mf4_b32(p12, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s12 = __riscv_vmerge_vvm_i32m1(vzero32, v12, k12, vl);

                        vbool32_t m20 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v20, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v20, max_value, vl), vl);
                        vuint32m1_t i20 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v20, m20, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p20 = __riscv_vluxei32_v_u8mf4(prime_u8, i20, vl);
                        vbool32_t k20 = __riscv_vmand_mm_b32(m20, __riscv_vmsne_vx_u8mf4_b32(p20, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s20 = __riscv_vmerge_vvm_i32m1(vzero32, v20, k20, vl);

                        vbool32_t m21 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v21, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v21, max_value, vl), vl);
                        vuint32m1_t i21 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v21, m21, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p21 = __riscv_vluxei32_v_u8mf4(prime_u8, i21, vl);
                        vbool32_t k21 = __riscv_vmand_mm_b32(m21, __riscv_vmsne_vx_u8mf4_b32(p21, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s21 = __riscv_vmerge_vvm_i32m1(vzero32, v21, k21, vl);

                        vbool32_t m22 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v22, 0, vl),
                                                            __riscv_vmsle_vx_i32m1_b32(v22, max_value, vl), vl);
                        vuint32m1_t i22 = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmerge_vvm_i32m1(vzero32, v22, m22, vl));
                        __riscv_vsetvl_e8mf4(vl);
                        vuint8mf4_t p22 = __riscv_vluxei32_v_u8mf4(prime_u8, i22, vl);
                        vbool32_t k22 = __riscv_vmand_mm_b32(m22, __riscv_vmsne_vx_u8mf4_b32(p22, 0, vl), vl);
                        __riscv_vsetvl_e32m1(vl);
                        vint32m1_t s22 = __riscv_vmerge_vvm_i32m1(vzero32, v22, k22, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, s22, vl);

                        __riscv_vse32_v_i32m1(out_sum + r * cols + c, sum, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int acc = 0;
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
                            if (v >= 0 && v <= max_value && prime_table[v]) {
                                acc += v;
                            }
                        }
                    }
                    out_sum[r * cols + c] = acc;
                }
            }
        }
    }
}
