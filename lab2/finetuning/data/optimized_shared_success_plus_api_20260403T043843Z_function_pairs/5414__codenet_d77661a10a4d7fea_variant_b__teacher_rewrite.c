/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5414
 * Dataset record id: teacher::codenet_d77661a10a4d7fea_variant_b::grounded_direct_v1
 * sample_id: codenet_d77661a10a4d7fea_variant_b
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
int accumulate_local_cooccurrence(const int *grid, int rows, int cols, int levels, int radius, int *cooc) {
    int ignored = 0;

    if (!grid || !cooc || rows <= 0 || cols <= 0 || levels <= 0 || radius < 1) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = grid[r * cols + c];
            if (center < 0 || center >= levels) {
                ++ignored;
                continue;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }

                    int neighbor = grid[row_base + cc];
                    if (neighbor < 0 || neighbor >= levels) {
                        ++ignored;
                        continue;
                    }

                    cooc[center * levels + neighbor] += 1;
                }
            }
        }
    }

    return ignored;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_local_cooccurrence(const int *grid, int rows, int cols, int levels, int radius, int *cooc)
{
    int ignored = 0;

    if (!grid || !cooc || rows <= 0 || cols <= 0 || levels <= 0 || radius < 1) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        const int row_center = r * cols;
        for (int c = 0; c < cols; ++c) {
            const int center = grid[row_center + c];
            if ((unsigned)center >= (unsigned)levels) {
                ++ignored;
                continue;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            const int cooc_base = center * levels;

            for (int rr = r0; rr <= r1; ++rr) {
                const int row_base = rr * cols;
                for (int cc = c0; cc <= c1;) {
                    const int remaining = c1 - cc + 1;
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const vint32m1_t vnei = __riscv_vle32_v_i32m1(grid + row_base + cc, vl);

                    const vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vnei, 0, vl);
                    const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vnei, levels, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lt, vl);

                    int self_in_chunk = 0;
                    if (rr == r) {
                        const int off = c - cc;
                        if ((unsigned)off < (unsigned)vl) {
                            self_in_chunk = 1;
                            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                            const vbool32_t m_notself =
                                __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)off, vl);
                            m_valid = __riscv_vmand_mm_b32(m_valid, m_notself, vl);
                        }
                    }

                    const unsigned long valid_count = __riscv_vcpop_m_b32(m_valid, vl);
                    ignored += (int)((unsigned long)(vl - (size_t)self_in_chunk) - valid_count);

                    vbool32_t m_rem = m_valid;
                    for (;;) {
                        const long first = __riscv_vfirst_m_b32(m_rem, vl);
                        if (first < 0) {
                            break;
                        }

                        const vint32m1_t vfirst_val =
                            __riscv_vslidedown_vx_i32m1(vnei, (size_t)first, vl);
                        const int value = __riscv_vmv_x_s_i32m1_i32(vfirst_val);

                        const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vnei, value, vl);
                        const vbool32_t m_this = __riscv_vmand_mm_b32(m_rem, m_eq, vl);
                        const unsigned long cnt = __riscv_vcpop_m_b32(m_this, vl);
                        cooc[cooc_base + value] += (int)cnt;

                        const vbool32_t m_noteq = __riscv_vmnot_m_b32(m_eq, vl);
                        m_rem = __riscv_vmand_mm_b32(m_rem, m_noteq, vl);
                    }

                    cc += (int)vl;
                }
            }
        }
    }

    return ignored;
}
