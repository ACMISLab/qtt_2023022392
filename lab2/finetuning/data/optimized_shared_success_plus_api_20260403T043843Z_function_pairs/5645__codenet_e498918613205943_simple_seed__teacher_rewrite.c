/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5645
 * Dataset record id: teacher::codenet_e498918613205943_simple_seed::grounded_direct_v1
 * sample_id: codenet_e498918613205943_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int mark_first_at_in_columns(int h, int w, const char *c, unsigned char *visited) {
    int i, j;
    int answer = 0;

    for (i = 0; i < h * w; ++i) {
        visited[i] = 0;
    }

    for (j = 0; j < w; ++j) {
        for (i = 0; i < h; ++i) {
            int idx = i * w + j;
            if (c[idx] == '@') {
                visited[idx] = 1;
                ++answer;
                break;
            }
        }
    }

    return answer;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_first_at_in_columns(int h, int w, const char *c, unsigned char *visited)
{
    int answer = 0;

    if (h > 0 && w > 0) {
        unsigned char col_done[w];

        for (int col = 0; col < w;) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(w - col));
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)(col_done + col), vz, vl);
            col += (int)vl;
        }

        for (int i = 0; i < h; ++i) {
            const uint8_t *row = (const uint8_t *)c + (size_t)i * (size_t)w;
            unsigned char *vrow = visited + (size_t)i * (size_t)w;

            for (int col = 0; col < w;) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(w - col));

                vuint8m8_t vchars = __riscv_vle8_v_u8m8(row + col, vl);
                vuint8m8_t vdone = __riscv_vle8_v_u8m8((const uint8_t *)(col_done + col), vl);

                vbool1_t m_not_done = __riscv_vmseq_vx_u8m8_b1(vdone, 0, vl);
                vbool1_t m_at = __riscv_vmseq_vx_u8m8_b1(vchars, (uint8_t)'@', vl);
                vbool1_t m_new = __riscv_vmand_mm_b1(m_not_done, m_at, vl);

                vuint8m8_t vout = __riscv_vmv_v_x_u8m8(0, vl);
                vout = __riscv_vmerge_vxm_u8m8(vout, 1, m_new, vl);
                __riscv_vse8_v_u8m8((uint8_t *)(vrow + col), vout, vl);

                vuint8m8_t vdone2 = __riscv_vmerge_vxm_u8m8(vdone, 1, m_new, vl);
                __riscv_vse8_v_u8m8((uint8_t *)(col_done + col), vdone2, vl);

                col += (int)vl;
            }
        }

        size_t vlmax32 = __riscv_vsetvl_e32m8((size_t)w);
        vuint32m8_t vacc = __riscv_vmv_v_x_u32m8(0, vlmax32);

        for (int col = 0; col < w;) {
            size_t vl = __riscv_vsetvl_e8m2((size_t)(w - col));
            vuint8m2_t vbytes = __riscv_vle8_v_u8m2((const uint8_t *)(col_done + col), vl);
            vuint16m4_t v16 = __riscv_vwaddu_vx_u16m4(vbytes, 0, vl);
            vuint32m8_t v32 = __riscv_vwaddu_vx_u32m8(v16, 0, vl);
            vacc = __riscv_vadd_vv_u32m8(vacc, v32, vl);
            col += (int)vl;
        }

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, __riscv_vsetvl_e32m1(1));
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m8_u32m1(vacc, vzero, vlmax32);
        answer = (int)__riscv_vmv_x_s_u32m1_u32(vsum);

        return answer;
    }

    return 0;
}
