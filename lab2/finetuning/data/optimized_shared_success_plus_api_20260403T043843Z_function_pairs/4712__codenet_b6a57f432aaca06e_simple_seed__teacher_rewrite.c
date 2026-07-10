/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4712
 * Dataset record id: teacher::codenet_b6a57f432aaca06e_simple_seed::grounded_direct_v1
 * sample_id: codenet_b6a57f432aaca06e_simple_seed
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
void shortest_path_relax(int s, const int *offset, const int *to, const int *cost, int *d, int *queue) {
    int head = 0;
    int tail = 0;
    d[s] = 0;
    queue[tail++] = s;
    while (head < tail) {
        int v = queue[head++];
        int i = offset[v];
        while (i < offset[v + 1]) {
            int t = to[i];
            int nd = d[v] + cost[i];
            if (d[t] > nd) {
                d[t] = nd;
                queue[tail++] = t;
            }
            i++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shortest_path_relax(int s, const int *offset, const int *to, const int *cost, int *d, int *queue)
{
    int head = 0;
    int tail = 0;

    d[s] = 0;
    queue[tail++] = s;

    while (head < tail) {
        int v = queue[head++];
        int dv = d[v];

        int i = offset[v];
        int end = offset[v + 1];

        while (i < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));

            vuint32m1_t vto_u = __riscv_vle32_v_u32m1((const uint32_t *)(to + i), vl);
            vint32m1_t vto = __riscv_vreinterpret_v_u32m1_i32m1(vto_u);
            vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + i), vl);
            vint32m1_t vnd = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv, vl);

            vuint32m1_t doff = __riscv_vsll_vx_u32m1(vto_u, 2, vl);
            vint32m1_t vdcur = __riscv_vloxei32_v_i32m1((const int32_t *)d, doff, vl);

            vbool32_t upd = __riscv_vmsgt_vv_i32m1_b32(vdcur, vnd, vl);
            unsigned long pop = __riscv_vcpop_m_b32(upd, vl);
            if (pop != 0) {
                __riscv_vsoxei32_v_i32m1_m(upd, (int32_t *)d, doff, vnd, vl);

                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vto, upd, vl);
                size_t vlq = __riscv_vsetvl_e32m1((size_t)pop);
                __riscv_vse32_v_i32m1((int32_t *)(queue + tail), packed, vlq);
                tail += (int)pop;
            }

            i += (int)vl;
        }
    }
}
