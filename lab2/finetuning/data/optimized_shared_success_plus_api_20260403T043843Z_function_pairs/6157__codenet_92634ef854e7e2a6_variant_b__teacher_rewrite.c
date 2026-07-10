/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6157
 * Dataset record id: teacher::codenet_92634ef854e7e2a6_variant_b::whitelist_strict_v1
 * sample_id: codenet_92634ef854e7e2a6_variant_b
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
void matrix_composite_neighborhood_score(int rows, int cols,
                                         const int matrix[rows][cols],
                                         int limit,
                                         unsigned char *composite,
                                         int out[rows][cols])
{
    if (rows <= 0 || cols <= 0 || limit < 2 || matrix == 0 || composite == 0 || out == 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int i = 2; i <= limit; ++i) {
        for (int j = 2; j <= limit / i; ++j) {
            composite[i * j] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r_begin = (r > 0) ? (r - 1) : r;
        int r_end = (r + 1 < rows) ? (r + 1) : r;
        for (int c = 0; c < cols; ++c) {
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;
            int acc = 0;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int v = matrix[rr][cc];
                    if (v >= 0 && v <= limit && composite[v]) {
                        acc += (rr == r && cc == c) ? 2 : 1;
                    }
                }
            }

            out[r][c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_composite_neighborhood_score(int rows, int cols, const int matrix[rows][cols], int limit, unsigned char *composite, int out[rows][cols])
{
    if (rows <= 0 || cols <= 0 || limit < 2 || matrix == 0 || composite == 0 || out == 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    composite[1] = 1;

    for (int i = 2; i <= limit; ++i) {
        for (int j = 2; j <= limit / i; ++j) {
            composite[i * j] = 1;
        }
    }

    uint32_t *comp32 = (uint32_t *)__builtin_alloca(((size_t)limit + 1u) * sizeof(uint32_t));
    for (int i = 0; i <= limit; ++i) {
        comp32[i] = (uint32_t)composite[i];
    }

    for (int r = 0; r < rows; ++r) {
        int r_begin = (r > 0) ? (r - 1) : r;
        int r_end = (r + 1 < rows) ? (r + 1) : r;

        if (cols == 1) {
            int c = 0;
            int c_begin = 0;
            int c_end = 0;
            int acc = 0;
            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int v = matrix[rr][cc];
                    if (v >= 0 && v <= limit && composite[v]) {
                        acc += (rr == r && cc == c) ? 2 : 1;
                    }
                }
            }
            out[r][0] = acc;
            continue;
        }

        {
            int c = 0;
            int c_begin = 0;
            int c_end = 1;
            int acc = 0;
            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int v = matrix[rr][cc];
                    if (v >= 0 && v <= limit && composite[v]) {
                        acc += (rr == r && cc == c) ? 2 : 1;
                    }
                }
            }
            out[r][0] = acc;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r_begin; rr <= r_end; ++rr) {
                int center_row = (rr == r);
                int wmid = center_row ? 2 : 1;

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&matrix[rr][c - 1], vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)&matrix[rr][c], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&matrix[rr][c + 1], vl);

                vbool32_t mleft_ge0 = __riscv_vmsge_vx_i32m1_b32(vleft, 0, vl);
                vbool32_t mleft_le = __riscv_vmsle_vx_i32m1_b32(vleft, limit, vl);
                vbool32_t mleft_range = __riscv_vmand_mm_b32(mleft_ge0, mleft_le, vl);
                vint32m1_t vleft_clamp = __riscv_vmax_vx_i32m1(vleft, 0, vl);
                vleft_clamp = __riscv_vmin_vx_i32m1(vleft_clamp, limit, vl);
                vint32m1_t vleft_idx = __riscv_vsll_vx_i32m1(vleft_clamp, 2, vl);
                vuint32m1_t vleft_uidx = __riscv_vreinterpret_v_i32m1_u32m1(vleft_idx);
                vuint32m1_t vleft_comp = __riscv_vluxei32_v_u32m1((const uint32_t *)comp32, vleft_uidx, vl);
                vbool32_t mleft_comp = __riscv_vmsne_vx_u32m1_b32(vleft_comp, 0u, vl);
                vbool32_t mleft = __riscv_vmand_mm_b32(mleft_range, mleft_comp, vl);
                vacc = __riscv_vadd_vx_i32m1_m(mleft, vacc, 1, vl);

                vbool32_t mmid_ge0 = __riscv_vmsge_vx_i32m1_b32(vmid, 0, vl);
                vbool32_t mmid_le = __riscv_vmsle_vx_i32m1_b32(vmid, limit, vl);
                vbool32_t mmid_range = __riscv_vmand_mm_b32(mmid_ge0, mmid_le, vl);
                vint32m1_t vmid_clamp = __riscv_vmax_vx_i32m1(vmid, 0, vl);
                vmid_clamp = __riscv_vmin_vx_i32m1(vmid_clamp, limit, vl);
                vint32m1_t vmid_idx = __riscv_vsll_vx_i32m1(vmid_clamp, 2, vl);
                vuint32m1_t vmid_uidx = __riscv_vreinterpret_v_i32m1_u32m1(vmid_idx);
                vuint32m1_t vmid_comp = __riscv_vluxei32_v_u32m1((const uint32_t *)comp32, vmid_uidx, vl);
                vbool32_t mmid_comp = __riscv_vmsne_vx_u32m1_b32(vmid_comp, 0u, vl);
                vbool32_t mmid = __riscv_vmand_mm_b32(mmid_range, mmid_comp, vl);
                vacc = __riscv_vadd_vx_i32m1_m(mmid, vacc, wmid, vl);

                vbool32_t mright_ge0 = __riscv_vmsge_vx_i32m1_b32(vright, 0, vl);
                vbool32_t mright_le = __riscv_vmsle_vx_i32m1_b32(vright, limit, vl);
                vbool32_t mright_range = __riscv_vmand_mm_b32(mright_ge0, mright_le, vl);
                vint32m1_t vright_clamp = __riscv_vmax_vx_i32m1(vright, 0, vl);
                vright_clamp = __riscv_vmin_vx_i32m1(vright_clamp, limit, vl);
                vint32m1_t vright_idx = __riscv_vsll_vx_i32m1(vright_clamp, 2, vl);
                vuint32m1_t vright_uidx = __riscv_vreinterpret_v_i32m1_u32m1(vright_idx);
                vuint32m1_t vright_comp = __riscv_vluxei32_v_u32m1((const uint32_t *)comp32, vright_uidx, vl);
                vbool32_t mright_comp = __riscv_vmsne_vx_u32m1_b32(vright_comp, 0u, vl);
                vbool32_t mright = __riscv_vmand_mm_b32(mright_range, mright_comp, vl);
                vacc = __riscv_vadd_vx_i32m1_m(mright, vacc, 1, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vacc, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int c_begin = c_last - 1;
            int c_end = c_last;
            int acc = 0;
            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int v = matrix[rr][cc];
                    if (v >= 0 && v <= limit && composite[v]) {
                        acc += (rr == r && cc == c_last) ? 2 : 1;
                    }
                }
            }
            out[r][c_last] = acc;
        }
    }
}
