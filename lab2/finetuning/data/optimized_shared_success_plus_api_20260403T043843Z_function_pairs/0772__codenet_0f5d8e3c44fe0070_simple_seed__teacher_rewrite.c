/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0772
 * Dataset record id: teacher::codenet_0f5d8e3c44fe0070_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f5d8e3c44fe0070_simple_seed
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
int simple_seed_count(const int *field, int h, int w) {
    int ans = 0;
    for (int pos = 0; pos < h * w; pos++) {
        int x = pos / w;
        int y = pos % w;
        if (field[pos]) {
            ans++;
            continue;
        }
        for (int i = 0; i < 2; i++) {
            int cx = x + (i == 0 ? -1 : 0);
            int cy = y + (i == 0 ? 0 : -1);
            if (cx >= 0 && cx < h && cy >= 0 && cy < w && !field[cx * w + cy]) {
                ans++;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_count(const int *field, int h, int w)
{
    if (h <= 0 || w <= 0) return 0;

    const int32_t *f = (const int32_t *)field;
    const size_t ws = (size_t)w;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int ans_scalar = 0;

    for (int x = 0; x < h; x++) {
        const int32_t *row = f + (size_t)x * ws;

        size_t y = 0;
        for (; y + vlmax <= ws; y += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(row + y, vlmax);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vlmax);
        }
        for (; y < ws; ++y) {
            if (row[y]) ans_scalar++;
        }

        if (ws >= 2) {
            size_t yl = 1;
            for (; yl + vlmax <= ws; yl += vlmax) {
                vint32m1_t cur = __riscv_vle32_v_i32m1(row + yl, vlmax);
                vint32m1_t left = __riscv_vle32_v_i32m1(row + yl - 1, vlmax);
                vbool32_t m_cur0 = __riscv_vmseq_vx_i32m1_b32(cur, 0, vlmax);
                vbool32_t m_left0 = __riscv_vmseq_vx_i32m1_b32(left, 0, vlmax);
                vbool32_t m_both = __riscv_vmand_mm_b32(m_cur0, m_left0, vlmax);
                vint32m1_t vcnt =
                    __riscv_vmerge_vxm_i32m1(vzero, 1, m_both, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vlmax);
            }
            for (; yl < ws; ++yl) {
                if (!row[yl] && !row[yl - 1]) ans_scalar++;
            }
        }

        if (x > 0) {
            const int32_t *up = row - ws;
            size_t yu = 0;
            for (; yu + vlmax <= ws; yu += vlmax) {
                vint32m1_t cur = __riscv_vle32_v_i32m1(row + yu, vlmax);
                vint32m1_t prev = __riscv_vle32_v_i32m1(up + yu, vlmax);
                vbool32_t m_cur0 = __riscv_vmseq_vx_i32m1_b32(cur, 0, vlmax);
                vbool32_t m_prev0 = __riscv_vmseq_vx_i32m1_b32(prev, 0, vlmax);
                vbool32_t m_both = __riscv_vmand_mm_b32(m_cur0, m_prev0, vlmax);
                vint32m1_t vcnt =
                    __riscv_vmerge_vxm_i32m1(vzero, 1, m_both, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vlmax);
            }
            for (; yu < ws; ++yu) {
                if (!row[yu] && !up[yu]) ans_scalar++;
            }
        }
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum_vec = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum_vec, vsum, vl1);
    return ans_scalar + (int)sum_vec;
}
