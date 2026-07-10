/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0970
 * Dataset record id: teacher::codenet_200ddf9c332e8fcb_simple_seed::grounded_direct_v1
 * sample_id: codenet_200ddf9c332e8fcb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int expand_bfs_cell_simple(const char *map, int *step, int rows, int cols, int idx) {
    int x = idx / cols;
    int y = idx % cols;
    int base = step[idx];
    for (int d = 0; d < 4; d++) {
        int tx = x + (d == 0) - (d == 1);
        int ty = y + (d == 2) - (d == 3);
        if ((unsigned)tx >= (unsigned)rows || (unsigned)ty >= (unsigned)cols) continue;
        int nidx = tx * cols + ty;
        if (map[nidx] == 'X' || step[nidx] != 0) continue;
        if (map[nidx] == 'T') return base;
        step[nidx] = base + 1;
    }
    return 0x7FFFFFFF;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_bfs_cell_simple(const char *map, int *step, int rows, int cols, int idx)
{
    int x = idx / cols;
    int y = idx % cols;
    int base = step[idx];

    if ((x + 1) < rows && x > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)2);
        if (vl == (size_t)2) {
            const int32_t *step_base = (const int32_t *)step + (ptrdiff_t)idx + (ptrdiff_t)cols;
            const int8_t *map_base = (const int8_t *)map + (ptrdiff_t)idx + (ptrdiff_t)cols;
            ptrdiff_t step_stride = -(ptrdiff_t)((ptrdiff_t)2 * (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t));
            ptrdiff_t map_stride = -(ptrdiff_t)((ptrdiff_t)2 * (ptrdiff_t)cols);

            vint32m4_t vstep = __riscv_vlse32_v_i32m4(step_base, step_stride, vl);
            vint8m1_t vmap8 = __riscv_vlse8_v_i8m1(map_base, map_stride, vl);
            vint16m2_t vmap16 = __riscv_vsext_vf2_i16m2(vmap8, vl);
            vint32m4_t vmap = __riscv_vsext_vf2_i32m4(vmap16, vl);

            vbool8_t m_step0 = __riscv_vmseq_vx_i32m4_b8(vstep, 0, vl);
            vbool8_t m_isX = __riscv_vmseq_vx_i32m4_b8(vmap, (int32_t)'X', vl);
            vbool8_t m_notX = __riscv_vmnot_m_b8(m_isX, vl);
            vbool8_t m_cand = __riscv_vmand_mm_b8(m_step0, m_notX, vl);

            vbool8_t m_isT = __riscv_vmseq_vx_i32m4_b8(vmap, (int32_t)'T', vl);
            vbool8_t m_t = __riscv_vmand_mm_b8(m_cand, m_isT, vl);

            vint32m4_t vnew = __riscv_vmv_v_x_i32m4(base + 1, vl);

            if (__riscv_vcpop_m_b8(m_t, vl) != 0) {
                vbool8_t m_before = __riscv_vmsbf_m_b8(m_t, vl);
                vbool8_t m_notT = __riscv_vmnot_m_b8(m_isT, vl);
                vbool8_t m_upd = __riscv_vmand_mm_b8(m_before, __riscv_vmand_mm_b8(m_cand, m_notT, vl), vl);
                __riscv_vsse32_v_i32m4_m(m_upd, (int32_t *)step_base, step_stride, vnew, vl);
                return base;
            } else {
                vbool8_t m_notT = __riscv_vmnot_m_b8(m_isT, vl);
                vbool8_t m_upd = __riscv_vmand_mm_b8(m_cand, m_notT, vl);
                __riscv_vsse32_v_i32m4_m(m_upd, (int32_t *)step_base, step_stride, vnew, vl);
            }
        } else {
            int tx = x + 1;
            int ty = y;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
            tx = x - 1;
            ty = y;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
    } else {
        {
            int tx = x + 1;
            int ty = y;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
        {
            int tx = x - 1;
            int ty = y;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
    }

    if ((y + 1) < cols && y > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)2);
        if (vl == (size_t)2) {
            const int32_t *step_base = (const int32_t *)step + (ptrdiff_t)idx + (ptrdiff_t)1;
            const int8_t *map_base = (const int8_t *)map + (ptrdiff_t)idx + (ptrdiff_t)1;
            ptrdiff_t step_stride = -(ptrdiff_t)((ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t));
            ptrdiff_t map_stride = -(ptrdiff_t)((ptrdiff_t)2);

            vint32m4_t vstep = __riscv_vlse32_v_i32m4(step_base, step_stride, vl);
            vint8m1_t vmap8 = __riscv_vlse8_v_i8m1(map_base, map_stride, vl);
            vint16m2_t vmap16 = __riscv_vsext_vf2_i16m2(vmap8, vl);
            vint32m4_t vmap = __riscv_vsext_vf2_i32m4(vmap16, vl);

            vbool8_t m_step0 = __riscv_vmseq_vx_i32m4_b8(vstep, 0, vl);
            vbool8_t m_isX = __riscv_vmseq_vx_i32m4_b8(vmap, (int32_t)'X', vl);
            vbool8_t m_notX = __riscv_vmnot_m_b8(m_isX, vl);
            vbool8_t m_cand = __riscv_vmand_mm_b8(m_step0, m_notX, vl);

            vbool8_t m_isT = __riscv_vmseq_vx_i32m4_b8(vmap, (int32_t)'T', vl);
            vbool8_t m_t = __riscv_vmand_mm_b8(m_cand, m_isT, vl);

            vint32m4_t vnew = __riscv_vmv_v_x_i32m4(base + 1, vl);

            if (__riscv_vcpop_m_b8(m_t, vl) != 0) {
                vbool8_t m_before = __riscv_vmsbf_m_b8(m_t, vl);
                vbool8_t m_notT = __riscv_vmnot_m_b8(m_isT, vl);
                vbool8_t m_upd = __riscv_vmand_mm_b8(m_before, __riscv_vmand_mm_b8(m_cand, m_notT, vl), vl);
                __riscv_vsse32_v_i32m4_m(m_upd, (int32_t *)step_base, step_stride, vnew, vl);
                return base;
            } else {
                vbool8_t m_notT = __riscv_vmnot_m_b8(m_isT, vl);
                vbool8_t m_upd = __riscv_vmand_mm_b8(m_cand, m_notT, vl);
                __riscv_vsse32_v_i32m4_m(m_upd, (int32_t *)step_base, step_stride, vnew, vl);
            }
        } else {
            int tx = x;
            int ty = y + 1;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
            tx = x;
            ty = y - 1;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
    } else {
        {
            int tx = x;
            int ty = y + 1;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
        {
            int tx = x;
            int ty = y - 1;
            if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols) {
                int nidx = tx * cols + ty;
                if (map[nidx] != 'X' && step[nidx] == 0) {
                    if (map[nidx] == 'T') return base;
                    step[nidx] = base + 1;
                }
            }
        }
    }

    return 0x7FFFFFFF;
}
