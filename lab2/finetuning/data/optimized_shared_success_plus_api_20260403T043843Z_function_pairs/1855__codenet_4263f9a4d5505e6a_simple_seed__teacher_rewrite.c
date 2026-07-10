/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1855
 * Dataset record id: teacher::codenet_4263f9a4d5505e6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_4263f9a4d5505e6a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int walk_open_cells(const char *table, unsigned char *iswalked, int n) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        if (!iswalked[i] && table[i] == '.') {
            iswalked[i] = 1;
            ++ans;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int walk_open_cells(const char *table, unsigned char *iswalked, int n)
{
    const uint8_t *t = (const uint8_t *)table;
    uint8_t *w = (uint8_t *)iswalked;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);

    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);
    vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        uint32_t rem = (uint32_t)(n - i);
        vbool8_t m = __riscv_vmsltu_vx_u32m4_b8(vid, rem, vlmax);

        vuint8m1_t vt = __riscv_vle8_v_u8m1_m(m, t + i, vlmax);
        vuint8m1_t vw = __riscv_vle8_v_u8m1_m(m, w + i, vlmax);

        vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(vt, (uint8_t)'.', vlmax);
        vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(vw, (uint8_t)0, vlmax);
        vbool8_t m_open = __riscv_vmand_mm_b8(m_dot, m_zero, vlmax);
        m_open = __riscv_vmand_mm_b8(m_open, m, vlmax);

        __riscv_vse8_v_u8m1_m(m_open, w + i, vones, vlmax);
        vacc = __riscv_vadd_vx_u32m4_m(m_open, vacc, 1u, vlmax);
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
