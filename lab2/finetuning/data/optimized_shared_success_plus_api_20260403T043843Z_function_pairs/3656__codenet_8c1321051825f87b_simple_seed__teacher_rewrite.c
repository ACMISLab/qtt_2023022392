/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3656
 * Dataset record id: teacher::codenet_8c1321051825f87b_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c1321051825f87b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int score_zero_first_triplet_run5(int *restrict l, int sc) {
    int found = 0;
    int start = 0;
    int n = 0;

    for (int x = 0; x < 3; ++x) {
        int nx = l[x];
        int take = (!found) && (l[x + 1] == nx) && (l[x + 2] == nx);
        start = take ? x : start;
        n = take ? nx : n;
        found |= take;
    }

    int running = found;
    for (int i = 0; i < 5; ++i) {
        int in_range = running && (i >= start);
        int eq = in_range && (l[i] == n);
        sc += eq ? l[i] : 0;
        l[i] = eq ? 0 : l[i];
        running = in_range ? eq : running;
    }

    return sc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_zero_first_triplet_run5(int *restrict l, int sc)
{
    int found = 0;
    int start = 0;
    int n = 0;

    for (int x = 0; x < 3; ++x) {
        int nx = l[x];
        int take = (!found) && (l[x + 1] == nx) && (l[x + 2] == nx);
        start = take ? x : start;
        n = take ? nx : n;
        found |= take;
    }

    if (!found) {
        return sc;
    }

    int run_end = start;
    while (run_end < 5 && l[run_end] == n) {
        ++run_end;
    }

    sc += n * (run_end - start);

    size_t vl = __riscv_vsetvl_e32m2((size_t)5);
    vint32m2_t v = __riscv_vle32_v_i32m2((const int32_t *)(const void *)l, vl);
    vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
    vbool16_t m_ge = __riscv_vmsgeu_vx_u32m2_b16(vid, (uint32_t)start, vl);
    vbool16_t m_lt = __riscv_vmsltu_vx_u32m2_b16(vid, (uint32_t)run_end, vl);
    vbool16_t m_in = __riscv_vmand_mm_b16(m_ge, m_lt, vl);
    vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);
    vint32m2_t vout = __riscv_vmerge_vvm_i32m2(v, vzero, m_in, vl);
    __riscv_vse32_v_i32m2((int32_t *)(void *)l, vout, vl);

    return sc;
}
