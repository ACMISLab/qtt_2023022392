/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2655
 * Dataset record id: teacher::codenet_618256bae0a8a59a_simple_seed::grounded_direct_v1
 * sample_id: codenet_618256bae0a8a59a_simple_seed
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
int relax_neighbors_step(const int offsets[4], const char *cells, int *dist, int n, int p) {
    int base = dist[p];
    int i;
    for (i = 0; i < 4; ++i) {
        int q = p + offsets[i];
        if (q >= 0 && q < n && cells[q] != 'X' && dist[q] == -1) {
            dist[q] = base + 1;
        }
    }
    return base;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_neighbors_step(const int offsets[4], const char *cells, int *dist, int n, int p)
{
    int base = dist[p];

    const size_t vl = __riscv_vsetvl_e32m4(4);
    vint32m4_t vo = __riscv_vle32_v_i32m4((const int32_t *)offsets, vl);
    vint32m4_t vq = __riscv_vadd_vx_i32m4(vo, (int32_t)p, vl);

    vbool8_t inrange = __riscv_vmsge_vx_i32m4_b8(vq, 0, vl);
    inrange = __riscv_vmand_mm_b8(inrange, __riscv_vmslt_vx_i32m4_b8(vq, n, vl), vl);

    int32_t qbuf[4];
    __riscv_vse32_v_i32m4(qbuf, vq, vl);
    vuint32m4_t q_u = __riscv_vle32_v_u32m4((const uint32_t *)qbuf, vl);

    vint8m1_t vc = __riscv_vloxei32_v_i8m1_m(inrange, (const int8_t *)cells, q_u, vl);
    vbool8_t mask = __riscv_vmand_mm_b8(inrange, __riscv_vmsne_vx_i8m1_b8(vc, (int8_t)'X', vl), vl);

    vuint32m4_t q_bytes = __riscv_vsll_vx_u32m4(q_u, 2, vl);
    vint32m4_t vd = __riscv_vloxei32_v_i32m4_m(mask, (const int32_t *)dist, q_bytes, vl);
    mask = __riscv_vmand_mm_b8(mask, __riscv_vmseq_vx_i32m4_b8(vd, -1, vl), vl);

    __riscv_vsoxei32_v_i32m4_m(mask, (int32_t *)dist, q_bytes, __riscv_vmv_v_x_i32m4(base + 1, vl), vl);

    return base;
}
