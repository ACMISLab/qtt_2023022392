/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4525
 * Dataset record id: teacher::codenet_aee87b14773be92e_variant_b::grounded_direct_v1
 * sample_id: codenet_aee87b14773be92e_variant_b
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
int detect_monotone_partition_block(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    int group_a[16];
    int group_b[16];

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) return 0;
    if (block_h * block_w > 16) return 0;

    int cells = block_h * block_w;
    int mask_limit = 1 << cells;

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            for (int mask = 0; mask < mask_limit; ++mask) {
                int acnt = 0;
                int bcnt = 0;

                for (int k = 0; k < cells; ++k) {
                    int r = k / block_w;
                    int c = k % block_w;
                    int v = matrix[(top + r) * stride + (left + c)];
                    if ((mask >> k) & 1) group_a[acnt++] = v;
                    else group_b[bcnt++] = v;
                }

                int ok = 1;
                for (int i = 1; i < acnt; ++i) {
                    if (group_a[i] < group_a[i - 1]) {
                        ok = 0;
                        break;
                    }
                }

                if (ok) {
                    for (int i = 1; i < bcnt; ++i) {
                        if (group_b[i] < group_b[i - 1]) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (ok) {
                    int border_sum = 0;
                    int inner_sum = 0;
                    for (int r = 0; r < block_h; ++r) {
                        for (int c = 0; c < block_w; ++c) {
                            int v = matrix[(top + r) * stride + (left + c)];
                            if (r == 0 || c == 0 || r == block_h - 1 || c == block_w - 1) border_sum += v;
                            else inner_sum += v;
                        }
                    }
                    if (border_sum >= inner_sum) return 1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_monotone_partition_block(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) return 0;
    if (block_h * block_w > 16) return 0;

    int cells = block_h * block_w;
    int mask_limit = 1 << cells;

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            int block_vals[16];

            for (int r = 0; r < block_h; ++r) {
                const int *src = matrix + (top + r) * stride + left;
                int *dst = block_vals + r * block_w;
                for (int c = 0; c < block_w; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(src + c, vl);
                    __riscv_vse32_v_i32m1(dst + c, v, vl);
                    c += (int)vl;
                }
            }

            int border_sum = 0;
            int inner_sum = 0;
            for (int r = 0; r < block_h; ++r) {
                for (int c = 0; c < block_w; ++c) {
                    int v = block_vals[r * block_w + c];
                    if (r == 0 || c == 0 || r == block_h - 1 || c == block_w - 1) border_sum += v;
                    else inner_sum += v;
                }
            }

            if (border_sum < inner_sum) continue;

            size_t vl = __riscv_vsetvl_e32m4((size_t)cells);
            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vint32m4_t vvals = __riscv_vle32_v_i32m4(block_vals, vl);

            for (int mask = 0; mask < mask_limit; ++mask) {
                vuint32m4_t vmask = __riscv_vmv_v_x_u32m4((uint32_t)mask, vl);
                vuint32m4_t vshift = __riscv_vsrl_vv_u32m4(vmask, vid, vl);
                vuint32m4_t vbits = __riscv_vand_vx_u32m4(vshift, 1u, vl);

                vbool8_t m_a = __riscv_vmsne_vx_u32m4_b8(vbits, 0, vl);
                size_t acnt = __riscv_vcpop_m_b8(m_a, vl);
                size_t bcnt = (size_t)cells - acnt;

                vint32m4_t v_a = __riscv_vcompress_vm_i32m4(vvals, m_a, vl);
                vbool8_t m_b = __riscv_vmseq_vx_u32m4_b8(vbits, 0, vl);
                vint32m4_t v_b = __riscv_vcompress_vm_i32m4(vvals, m_b, vl);

                if (acnt > 1) {
                    vint32m4_t vnext = __riscv_vslidedown_vx_i32m4(v_a, 1, vl);
                    vbool8_t mpos = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)(acnt - 1), vl);
                    vbool8_t mviol = __riscv_vmslt_vv_i32m4_b8(vnext, v_a, vl);
                    mviol = __riscv_vmand_mm_b8(mpos, mviol, vl);
                    if (__riscv_vfirst_m_b8(mviol, vl) >= 0) continue;
                }

                if (bcnt > 1) {
                    vint32m4_t vnext = __riscv_vslidedown_vx_i32m4(v_b, 1, vl);
                    vbool8_t mpos = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)(bcnt - 1), vl);
                    vbool8_t mviol = __riscv_vmslt_vv_i32m4_b8(vnext, v_b, vl);
                    mviol = __riscv_vmand_mm_b8(mpos, mviol, vl);
                    if (__riscv_vfirst_m_b8(mviol, vl) >= 0) continue;
                }

                return 1;
            }
        }
    }

    return 0;
}
