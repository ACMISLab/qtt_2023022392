/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2448
 * Dataset record id: teacher::codenet_58ed359b2c79c4cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_58ed359b2c79c4cb_simple_seed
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
int apply_banishes_and_fall(
    int rows,
    int stones[restrict static 1][5],
    const unsigned char banishes[restrict static 1][5],
    void (*fall)(int (*)[5], int))
{
    int score = 0;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < 5; ++x) {
            int v = stones[y][x];
            int b = banishes[y][x] != 0;
            score += b ? v : 0;
            stones[y][x] = b ? -1 : v;
        }
    }
    if (score) {
        fall(stones, rows);
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_banishes_and_fall(int rows, int stones[restrict static 1][5], const unsigned char banishes[restrict static 1][5], void (*fall)(int (*)[5], int))
{
    const int total = rows * 5;
    if (total <= 0) {
        return 0;
    }

    int32_t *stones_flat = (int32_t *)&stones[0][0];
    const uint8_t *banishes_flat = (const uint8_t *)&banishes[0][0];

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)total);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vlmax);
    const vint32m4_t vminus1 = __riscv_vmv_v_x_i32m4(-1, vlmax);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int i = 0; i < total; i += (int)vlmax) {
        const int remaining = total - i;
        const vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vlmax);

        const vint32m4_t vstones = __riscv_vle32_v_i32m4_m(m_act, stones_flat + i, vlmax);
        const vuint8m1_t vban = __riscv_vle8_v_u8m1_m(m_act, banishes_flat + i, vlmax);
        const vbool8_t m_b0 = __riscv_vmsne_vx_u8m1_b8(vban, 0, vlmax);
        const vbool8_t m_b = __riscv_vmand_mm_b8(m_act, m_b0, vlmax);

        __riscv_vse32_v_i32m4_m(m_b, stones_flat + i, vminus1, vlmax);

        const vint32m4_t vsel = __riscv_vmerge_vvm_i32m4(vzero, vstones, m_b, vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, vsel, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero1, vlmax);

    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vsum, vl1);
    const int score = (int)out[0];

    if (score) {
        fall(stones, rows);
    }
    return score;
}
