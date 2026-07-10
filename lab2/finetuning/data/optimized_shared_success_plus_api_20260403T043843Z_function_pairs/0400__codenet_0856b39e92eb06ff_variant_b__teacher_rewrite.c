/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0400
 * Dataset record id: teacher::codenet_0856b39e92eb06ff_variant_b::grounded_direct_v1
 * sample_id: codenet_0856b39e92eb06ff_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int compute_block_gcd_map(const int *matrix, int rows, int cols, int block_h, int block_w, int *out_map) {
    if (!matrix || !out_map || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;
    int br = 0;

    while (br < rows) {
        int bc = 0;
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        while (bc < cols) {
            int c_limit = bc + block_w;
            if (c_limit > cols) {
                c_limit = cols;
            }

            unsigned int g = 0U;
            int r = br;

            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
                    int v = matrix[r * cols + c];
                    unsigned int a = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                    if (a != 0U) {
                        if (g == 0U) {
                            g = a;
                        } else {
                            unsigned int x = g;
                            unsigned int y = a;

                            if (x < y) {
                                unsigned int t = x;
                                x = y;
                                y = t;
                            }

                            while (y != 0U) {
                                unsigned int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            out_map[out_idx++] = (int)g;
            bc += block_w;
        }

        br += block_h;
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_gcd_map(const int *matrix, int rows, int cols, int block_h, int block_w, int *out_map)
{
    if (!matrix || !out_map || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        const int full_blocks = cols / block_w;
        const int full_cols = full_blocks * block_w;

        int bc_block = 0;
        while (bc_block + 1 < full_blocks) {
            int blocks_remaining = full_blocks - bc_block;
            size_t vlb = __riscv_vsetvl_e32m1((size_t)blocks_remaining);
            if (vlb < 2) {
                break;
            }

            int bc = bc_block * block_w;
            ptrdiff_t byte_stride = (ptrdiff_t)block_w * (ptrdiff_t)sizeof(int);
            vuint32m1_t vg = __riscv_vmv_v_x_u32m1(0U, vlb);

            for (int r = br; r < r_limit; ++r) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (size_t)r * (size_t)cols + (size_t)bc);

                for (int x = 0; x < block_w; ++x) {
                    vint32m1_t vv = __riscv_vlse32_v_i32m1(row_ptr + x, byte_stride, vlb);
                    vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vlb);
                    vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, sign, vlb), sign, vlb);
                    vuint32m1_t va = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

                    vbool32_t m_g0 = __riscv_vmseq_vx_u32m1_b32(vg, 0U, vlb);
                    vg = __riscv_vmerge_vvm_u32m1(vg, va, m_g0, vlb);

                    vbool32_t m_a1 = __riscv_vmseq_vx_u32m1_b32(va, 1U, vlb);
                    if (__riscv_vcpop_m_b32(m_a1, vlb)) {
                        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1U, vlb);
                        vg = __riscv_vmerge_vvm_u32m1(vg, vone, m_a1, vlb);
                    }

                    vbool32_t m_vg_nz = __riscv_vmsne_vx_u32m1_b32(vg, 0U, vlb);
                    vbool32_t m_va_nz = __riscv_vmsne_vx_u32m1_b32(va, 0U, vlb);
                    vbool32_t m_vg_not1 = __riscv_vmsne_vx_u32m1_b32(vg, 1U, vlb);
                    vbool32_t m_va_not1 = __riscv_vmsne_vx_u32m1_b32(va, 1U, vlb);

                    vbool32_t m_do = __riscv_vmand_mm_b32(m_vg_nz, m_va_nz, vlb);
                    m_do = __riscv_vmand_mm_b32(m_do, m_vg_not1, vlb);
                    m_do = __riscv_vmand_mm_b32(m_do, m_va_not1, vlb);

                    if (__riscv_vcpop_m_b32(m_do, vlb)) {
                        vuint32m1_t x = vg;
                        vuint32m1_t y = va;
                        vbool32_t m = __riscv_vmand_mm_b32(m_do, __riscv_vmsne_vx_u32m1_b32(y, 0U, vlb), vlb);

                        while (__riscv_vcpop_m_b32(m, vlb)) {
                            vuint32m1_t rem = __riscv_vremu_vv_u32m1_m(m, x, y, vlb);
                            x = __riscv_vmerge_vvm_u32m1(x, y, m, vlb);
                            y = __riscv_vmerge_vvm_u32m1(y, rem, m, vlb);
                            m = __riscv_vmand_mm_b32(m_do, __riscv_vmsne_vx_u32m1_b32(y, 0U, vlb), vlb);
                        }

                        vg = __riscv_vmerge_vvm_u32m1(vg, x, m_do, vlb);
                    }
                }
            }

            __riscv_vse32_v_i32m1(out_map + out_idx, __riscv_vreinterpret_v_u32m1_i32m1(vg), vlb);
            out_idx += (int)vlb;
            bc_block += (int)vlb;
        }

        for (; bc_block < full_blocks; ++bc_block) {
            int bc = bc_block * block_w;
            int c_limit = bc + block_w;

            unsigned int g = 0U;
            for (int r = br; r < r_limit; ++r) {
                const int *row_ptr = matrix + (size_t)r * (size_t)cols;
                for (int c = bc; c < c_limit; ++c) {
                    int v = row_ptr[c];
                    unsigned int a = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (a == 0U) {
                        continue;
                    }
                    if (g == 0U) {
                        g = a;
                    } else {
                        unsigned int x = g;
                        unsigned int y = a;
                        while (y != 0U) {
                            unsigned int rem = x % y;
                            x = y;
                            y = rem;
                        }
                        g = x;
                    }
                    if (g == 1U) {
                        break;
                    }
                }
                if (g == 1U) {
                    break;
                }
            }

            out_map[out_idx++] = (int)g;
        }

        if (full_cols < cols) {
            int bc = full_cols;
            int c_limit = cols;

            unsigned int g = 0U;
            for (int r = br; r < r_limit; ++r) {
                const int *row_ptr = matrix + (size_t)r * (size_t)cols;
                for (int c = bc; c < c_limit; ++c) {
                    int v = row_ptr[c];
                    unsigned int a = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (a == 0U) {
                        continue;
                    }
                    if (g == 0U) {
                        g = a;
                    } else {
                        unsigned int x = g;
                        unsigned int y = a;
                        while (y != 0U) {
                            unsigned int rem = x % y;
                            x = y;
                            y = rem;
                        }
                        g = x;
                    }
                    if (g == 1U) {
                        break;
                    }
                }
                if (g == 1U) {
                    break;
                }
            }

            out_map[out_idx++] = (int)g;
        }
    }

    return out_idx;
}
