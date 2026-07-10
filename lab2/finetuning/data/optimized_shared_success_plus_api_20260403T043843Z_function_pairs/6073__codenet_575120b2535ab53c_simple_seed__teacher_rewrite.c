/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6073
 * Dataset record id: teacher::codenet_575120b2535ab53c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_575120b2535ab53c_simple_seed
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
int relax_open_cells(const char *board, int *dist, int n, int cur_dist) {
    int i = 0;
    int updates = 0;
    while (i < n) {
        if (board[i] != 'X' && dist[i] > cur_dist + 1) {
            dist[i] = cur_dist + 1;
            ++updates;
        }
        ++i;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_open_cells(const char *board, int *dist, int n, int cur_dist)
{
    int new_dist = cur_dist + 1;

    if (n <= 0) {
        return 0;
    }

    const size_t n_elts = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m4(n_elts);

    vint32m4_t vnew = __riscv_vmv_v_x_i32m4((int32_t)new_dist, vl);
    vint32m4_t vcount = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

    size_t i = 0;
    for (; i + vl <= n_elts; i += vl) {
        vuint8m1_t vb = __riscv_vle8_v_u8m1((const uint8_t *)(board + i), vl);
        vbool8_t m_open = __riscv_vmsne_vx_u8m1_b8(vb, (uint8_t)'X', vl);

        vint32m4_t vdist = __riscv_vle32_v_i32m4((const int32_t *)(dist + i), vl);
        vbool8_t m_far = __riscv_vmsgt_vx_i32m4_b8(vdist, (int32_t)new_dist, vl);

        vbool8_t m_upd = __riscv_vmand_mm_b8(m_open, m_far, vl);

        vint32m4_t vout = __riscv_vmerge_vvm_i32m4(vdist, vnew, m_upd, vl);
        __riscv_vse32_v_i32m4((int32_t *)(dist + i), vout, vl);

        vint32m4_t vinc = __riscv_vmerge_vvm_i32m4(vzero, vone, m_upd, vl);
        vcount = __riscv_vadd_vv_i32m4(vcount, vinc, vl);
    }

    int updates = 0;
    {
        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vcount, vacc0, vl);
        __riscv_vse32_v_i32m1((int32_t *)&updates, vsum, 1);
    }

    for (; i < n_elts; ++i) {
        if (board[i] != 'X' && dist[i] > new_dist) {
            dist[i] = new_dist;
            ++updates;
        }
    }

    return updates;
}
