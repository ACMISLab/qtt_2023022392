/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1976
 * Dataset record id: teacher::codenet_476b58191b45e116_variant_b::grounded_direct_v1
 * sample_id: codenet_476b58191b45e116_variant_b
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
int has_monotone_partition_block(const int *matrix, int rows, int cols, int stride)
{
    int top, left, r, c, k;
    int block[16];
    int part_a[16];
    int part_b[16];

    if (rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    for (top = 0; top <= rows - 4; ++top) {
        for (left = 0; left <= cols - 4; ++left) {
            k = 0;
            for (r = 0; r < 4; ++r) {
                for (c = 0; c < 4; ++c) {
                    block[k++] = matrix[(top + r) * stride + (left + c)];
                }
            }

            for (unsigned int mask = 1; mask < 65535u; ++mask) {
                int a_len = 0;
                int b_len = 0;
                int ok = 1;

                for (k = 0; k < 16; ++k) {
                    if ((mask >> k) & 1u) {
                        part_a[a_len++] = block[k];
                    } else {
                        part_b[b_len++] = block[k];
                    }
                }

                if (a_len == 0 || b_len == 0) {
                    continue;
                }

                for (k = 1; k < a_len; ++k) {
                    if (part_a[k] < part_a[k - 1]) {
                        ok = 0;
                        break;
                    }
                }

                if (ok) {
                    for (k = 1; k < b_len; ++k) {
                        if (part_b[k] < part_b[k - 1]) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    return 1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_monotone_partition_block(const int *matrix, int rows, int cols, int stride)
{
    int block[16];

    if (rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    const int int_min = (-2147483647 - 1);
    const int int_max = 2147483647;

    for (int top = 0; top <= rows - 4; ++top) {
        for (int left = 0; left <= cols - 4; ++left) {
            for (int r = 0; r < 4; ++r) {
                const int32_t *src = (const int32_t *)(matrix + (top + r) * stride + left);
                size_t vl4 = __riscv_vsetvl_e32m1((size_t)4);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(src, vl4);
                __riscv_vse32_v_i32m1((int32_t *)(block + 4 * r), vrow, vl4);
            }

            size_t vl16 = __riscv_vsetvl_e32m4((size_t)16);
            vint32m4_t vx = __riscv_vle32_v_i32m4((const int32_t *)block, vl16);

            vint32m4_t vprefix_max = vx;
            vint32m4_t vmin = __riscv_vmv_v_x_i32m4(int_min, vl16);
            for (size_t off = 1; off < vl16; off <<= 1) {
                vint32m4_t shifted = __riscv_vslideup_vx_i32m4(vmin, vprefix_max, off, vl16);
                vprefix_max = __riscv_vmax_vv_i32m4(vprefix_max, shifted, vl16);
            }
            vint32m4_t vprefix_before = __riscv_vslideup_vx_i32m4(vmin, vprefix_max, 1, vl16);

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl16);
            vuint32m4_t rid = __riscv_vrsub_vx_u32m4(vid, 15u, vl16);
            vint32m4_t vrev = __riscv_vrgather_vv_i32m4(vx, rid, vl16);

            vint32m4_t vprefix_min_rev = vrev;
            vint32m4_t vmax = __riscv_vmv_v_x_i32m4(int_max, vl16);
            for (size_t off = 1; off < vl16; off <<= 1) {
                vint32m4_t shifted = __riscv_vslideup_vx_i32m4(vmax, vprefix_min_rev, off, vl16);
                vprefix_min_rev = __riscv_vmin_vv_i32m4(vprefix_min_rev, shifted, vl16);
            }

            vint32m4_t vrev_after = __riscv_vslideup_vx_i32m4(vmax, vprefix_min_rev, 1, vl16);
            vint32m4_t vsuffix_after = __riscv_vrgather_vv_i32m4(vrev_after, rid, vl16);

            vbool8_t m_prev_gt = __riscv_vmsgt_vv_i32m4_b8(vprefix_before, vx, vl16);
            vbool8_t m_next_lt = __riscv_vmslt_vv_i32m4_b8(vsuffix_after, vx, vl16);
            vbool8_t m_bad = __riscv_vmand_mm_b8(m_prev_gt, m_next_lt, vl16);

            if (__riscv_vfirst_m_b8(m_bad, vl16) < 0) {
                return 1;
            }
        }
    }

    return 0;
}
