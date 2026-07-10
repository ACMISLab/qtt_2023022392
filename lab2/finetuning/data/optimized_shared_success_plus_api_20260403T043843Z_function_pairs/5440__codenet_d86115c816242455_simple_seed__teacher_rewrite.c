/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5440
 * Dataset record id: teacher::codenet_d86115c816242455_simple_seed::grounded_direct_v1
 * sample_id: codenet_d86115c816242455_simple_seed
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
void relax_neighbors(int u, int degree, const int *to, const long long *w, long long *dist, const unsigned char *used) {
    long long du = dist[u];
    for (int i = 0; i < degree; i++) {
        int v = to[i];
        long long nd = du + w[i];
        if (!used[v] && dist[v] > nd) {
            dist[v] = nd;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_neighbors(int u, int degree, const int *to, const long long *w, long long *dist, const unsigned char *used)
{
    if (degree <= 0) return;

    long long du_ll = dist[u];
    int64_t du = (int64_t)du_ll;

    int i = 0;
    while (i < degree) {
        size_t vl = __riscv_vsetvl_e64m8((size_t)(degree - i));

        vint64m8_t vw = __riscv_vle64_v_i64m8((const int64_t *)(w + i), vl);
        vint64m8_t vnd = __riscv_vadd_vx_i64m8(vw, du, vl);

        vuint32m4_t vidx = __riscv_vle32_v_u32m4((const uint32_t *)(to + i), vl);
        vuint8m1_t vused = __riscv_vluxei32_v_u8m1((const uint8_t *)used, vidx, vl);
        vbool8_t m_unused = __riscv_vmseq_vx_u8m1_b8(vused, 0, vl);

        vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx, 3, vl);
        vint64m8_t vold = __riscv_vluxei32_v_i64m8((const int64_t *)dist, vidx_bytes, vl);
        vbool8_t m_lt = __riscv_vmslt_vv_i64m8_b8(vnd, vold, vl);
        vbool8_t m_update = __riscv_vmand_mm_b8(m_unused, m_lt, vl);

        __riscv_vsuxei32_v_i64m8_m(m_update, (int64_t *)dist, vidx_bytes, vnd, vl);

        i += (int)vl;
    }
}
