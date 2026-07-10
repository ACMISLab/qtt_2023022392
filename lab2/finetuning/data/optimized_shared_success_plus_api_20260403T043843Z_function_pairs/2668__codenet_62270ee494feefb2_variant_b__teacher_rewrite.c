/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2668
 * Dataset record id: teacher::codenet_62270ee494feefb2_variant_b::grounded_direct_v1
 * sample_id: codenet_62270ee494feefb2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int neighbor_bitflip_accumulate(const unsigned int *matrix, int rows, int cols, unsigned short *out_map) {
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    int total = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            unsigned int center = matrix[idx];
            unsigned short local = 0;

            if (c > 0) {
                unsigned int x = center ^ matrix[idx - 1];
                while (x) {
                    x &= (x - 1u);
                    local++;
                }
            }
            if (c + 1 < cols) {
                unsigned int x = center ^ matrix[idx + 1];
                while (x) {
                    x &= (x - 1u);
                    local++;
                }
            }
            if (r > 0) {
                unsigned int x = center ^ matrix[idx - cols];
                while (x) {
                    x &= (x - 1u);
                    local++;
                }
            }
            if (r + 1 < rows) {
                unsigned int x = center ^ matrix[idx + cols];
                while (x) {
                    x &= (x - 1u);
                    local++;
                }
            }

            out_map[idx] = local;
            total += (int)local;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighbor_bitflip_accumulate(const unsigned int *matrix, int rows, int cols, unsigned short *out_map)
{
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total = 0;
    int mid_len = cols - 2;

    size_t vlmax = 0;
    vuint32m2_t vsum = __riscv_vmv_v_x_u32m2(0u, (size_t)1);
    if (mid_len > 0) {
        vlmax = __riscv_vsetvl_e32m2((size_t)mid_len);
        vsum = __riscv_vmv_v_x_u32m2(0u, vlmax);
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int has_up = (r > 0);
        int has_down = (r + 1 < rows);

        {
            int idx = row_base;
            unsigned int center = matrix[idx];
            unsigned int local = 0;

            if (cols > 1) {
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx + 1]);
            }
            if (has_up) {
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx - cols]);
            }
            if (has_down) {
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx + cols]);
            }

            out_map[idx] = (unsigned short)local;
            total += (int)local;
        }

        if (mid_len > 0) {
            int processed = 0;

            while (processed + (int)vlmax <= mid_len) {
                size_t vl = vlmax;
                int idx_mid = row_base + 1 + processed;

                vuint32m2_t vcenter = __riscv_vle32_v_u32m2((const uint32_t *)(matrix + idx_mid), vl);
                vuint32m2_t vleft = __riscv_vle32_v_u32m2((const uint32_t *)(matrix + idx_mid - 1), vl);
                vuint32m2_t vright = __riscv_vle32_v_u32m2((const uint32_t *)(matrix + idx_mid + 1), vl);

                vuint32m2_t vx = __riscv_vxor_vv_u32m2(vcenter, vleft, vl);
                vuint32m2_t vt = __riscv_vsrl_vx_u32m2(vx, 1, vl);
                vt = __riscv_vand_vx_u32m2(vt, 0x55555555u, vl);
                vx = __riscv_vsub_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 2, vl);
                vt = __riscv_vand_vx_u32m2(vt, 0x33333333u, vl);
                vx = __riscv_vand_vx_u32m2(vx, 0x33333333u, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 4, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vx = __riscv_vand_vx_u32m2(vx, 0x0F0F0F0Fu, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 8, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 16, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vuint32m2_t vlocal = __riscv_vand_vx_u32m2(vx, 0x3Fu, vl);

                vx = __riscv_vxor_vv_u32m2(vcenter, vright, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 1, vl);
                vt = __riscv_vand_vx_u32m2(vt, 0x55555555u, vl);
                vx = __riscv_vsub_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 2, vl);
                vt = __riscv_vand_vx_u32m2(vt, 0x33333333u, vl);
                vx = __riscv_vand_vx_u32m2(vx, 0x33333333u, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 4, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vx = __riscv_vand_vx_u32m2(vx, 0x0F0F0F0Fu, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 8, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vt = __riscv_vsrl_vx_u32m2(vx, 16, vl);
                vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                vx = __riscv_vand_vx_u32m2(vx, 0x3Fu, vl);
                vlocal = __riscv_vadd_vv_u32m2(vlocal, vx, vl);

                if (has_up) {
                    vuint32m2_t vup = __riscv_vle32_v_u32m2((const uint32_t *)(matrix + idx_mid - cols), vl);
                    vx = __riscv_vxor_vv_u32m2(vcenter, vup, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 1, vl);
                    vt = __riscv_vand_vx_u32m2(vt, 0x55555555u, vl);
                    vx = __riscv_vsub_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 2, vl);
                    vt = __riscv_vand_vx_u32m2(vt, 0x33333333u, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x33333333u, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 4, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x0F0F0F0Fu, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 8, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 16, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x3Fu, vl);
                    vlocal = __riscv_vadd_vv_u32m2(vlocal, vx, vl);
                }

                if (has_down) {
                    vuint32m2_t vdown = __riscv_vle32_v_u32m2((const uint32_t *)(matrix + idx_mid + cols), vl);
                    vx = __riscv_vxor_vv_u32m2(vcenter, vdown, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 1, vl);
                    vt = __riscv_vand_vx_u32m2(vt, 0x55555555u, vl);
                    vx = __riscv_vsub_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 2, vl);
                    vt = __riscv_vand_vx_u32m2(vt, 0x33333333u, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x33333333u, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 4, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x0F0F0F0Fu, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 8, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vt = __riscv_vsrl_vx_u32m2(vx, 16, vl);
                    vx = __riscv_vadd_vv_u32m2(vx, vt, vl);
                    vx = __riscv_vand_vx_u32m2(vx, 0x3Fu, vl);
                    vlocal = __riscv_vadd_vv_u32m2(vlocal, vx, vl);
                }

                vuint16m1_t vlocal16 = __riscv_vnsrl_wx_u16m1(vlocal, 0, vl);
                __riscv_vse16_v_u16m1((uint16_t *)(out_map + idx_mid), vlocal16, vl);
                vsum = __riscv_vadd_vv_u32m2(vsum, vlocal, vl);

                processed += (int)vl;
            }

            while (processed < mid_len) {
                int idx = row_base + 1 + processed;
                unsigned int center = matrix[idx];
                unsigned int local = 0;

                local += (unsigned int)__builtin_popcount(center ^ matrix[idx - 1]);
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx + 1]);
                if (has_up) {
                    local += (unsigned int)__builtin_popcount(center ^ matrix[idx - cols]);
                }
                if (has_down) {
                    local += (unsigned int)__builtin_popcount(center ^ matrix[idx + cols]);
                }

                out_map[idx] = (unsigned short)local;
                total += (int)local;
                ++processed;
            }
        }

        if (cols > 1) {
            int idx = row_base + cols - 1;
            unsigned int center = matrix[idx];
            unsigned int local = 0;

            local += (unsigned int)__builtin_popcount(center ^ matrix[idx - 1]);
            if (has_up) {
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx - cols]);
            }
            if (has_down) {
                local += (unsigned int)__builtin_popcount(center ^ matrix[idx + cols]);
            }

            out_map[idx] = (unsigned short)local;
            total += (int)local;
        }
    }

    if (mid_len > 0) {
        vuint32m1_t vred = __riscv_vredsum_vs_u32m2_u32m1(vsum, __riscv_vmv_v_x_u32m1(0u, (size_t)1), vlmax);
        unsigned int vec_total = 0;
        __riscv_vse32_v_u32m1(&vec_total, vred, (size_t)1);
        total += (int)vec_total;
    }

    return total;
}
