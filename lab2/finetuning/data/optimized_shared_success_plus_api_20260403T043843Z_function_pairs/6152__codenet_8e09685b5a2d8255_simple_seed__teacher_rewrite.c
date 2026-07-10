/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6152
 * Dataset record id: teacher::codenet_8e09685b5a2d8255_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8e09685b5a2d8255_simple_seed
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
int update_ans_from_matrix(const int *M, int r, int c, int ans) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int on = 0;
        for (int j = 0; j < r; j++) {
            if (M[j * c + i] == 1) {
                on++;
            }
        }
        res += (on > (r - on)) ? on : (r - on);
    }
    return (ans > res) ? ans : res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans_from_matrix(const int *M, int r, int c, int ans)
{
    if (r <= 0 || c <= 0) {
        return (ans > 0) ? ans : 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vlmax);

    for (int i = 0; i < c; i += (int)vlmax) {
        const size_t remaining = (size_t)(c - i);
        const vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int j = 0; j < r; ++j) {
            const int32_t *base = (const int32_t *)(M + (size_t)j * (size_t)c + (size_t)i);
            const vint32m1_t v = __riscv_vle32_v_i32m1_m(m_act, base, vlmax);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m_act, vlmax);
            const vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
            vcount = __riscv_vadd_vv_i32m1(vcount, inc, vlmax);
        }

        const vint32m1_t voff = __riscv_vsub_vv_i32m1(vr, vcount, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, voff, vlmax);
        vmax = __riscv_vmerge_vxm_i32m1(vmax, 0, __riscv_vmnot_m_b32(m_act, vlmax), vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vlmax);
    }

    const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    const int res = __riscv_vmv_x_s_i32m1_i32(vres);
    return (ans > res) ? ans : res;
}
